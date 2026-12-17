"""CPU-only recorded-game sequencer. No LLM, capture, network, or game inputs.
OpenCV sparse LK + affine camera compensation; optional installed Zoo NanoDet.
All trajectories are SCREEN SPACE. Object names are COCO appearance hypotheses.
Instructions are experimental procedural suggestions, not trained game-playing AI.
"""
from __future__ import annotations
import argparse
from collections import Counter, deque
from dataclasses import dataclass, field
import hashlib, importlib.util, json, math, queue, threading, time
from pathlib import Path
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
COCO = ('person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier toothbrush').split()
DEFAULT_MODEL = ROOT/'models'/'nanodet'

def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)

def iou(a, b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0])); h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=w*h; union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area
    return area/union if union>0 else 0.0

def transform_box(box, matrix, width, height):
    p=np.array([[box[0],box[1]],[box[2],box[1]],[box[2],box[3]],[box[0],box[3]]],np.float32)
    p=p @ matrix[:,:2].T+matrix[:,2]
    lo=p.min(axis=0); hi=p.max(axis=0)
    return [float(np.clip(lo[0],0,width)),float(np.clip(lo[1],0,height)),float(np.clip(hi[0],0,width)),float(np.clip(hi[1],0,height))]

def put_latest(q, value):
    replaced=False
    try: q.put_nowait(value)
    except queue.Full:
        try: q.get_nowait(); replaced=True
        except queue.Empty: pass
        try: q.put_nowait(value)
        except queue.Full: replaced=True
    return replaced

def ordered_nanodet_outputs(outputs, classes=80, regression_channels=32):
    """OpenCV 5 returns class heads first; Zoo expects interleaved stride heads."""
    heads={}
    for output in outputs:
        if output.ndim!=3 or output.shape[0]!=1 or not np.isfinite(output).all():
            raise ValueError('Unexpected or nonfinite NanoDet output tensor')
        rows,channels=output.shape[1:]
        if channels not in (classes,regression_channels) or (rows,channels) in heads:
            raise ValueError('Unexpected or duplicate NanoDet output head')
        heads[rows,channels]=output
    levels=sorted({rows for rows,channels in heads},reverse=True)
    expected=(2704,676,169,36)[:len(levels)]
    if tuple(levels)!=expected or len(heads)!=2*len(levels) or len(levels)<3:
        raise ValueError('NanoDet heads do not match 416-pixel stride geometry')
    return [heads[rows,channels] for rows in levels for channels in (classes,regression_channels)]

class NanoDetector:
    def __init__(self, folder=DEFAULT_MODEL):
        helper=Path(folder)/'nanodet.py'; weights=Path(folder)/'object_detection_nanodet_2022nov.onnx'
        if not helper.is_file() or not weights.is_file(): raise FileNotFoundError('Installed NanoDet helper/weights required')
        spec=importlib.util.spec_from_file_location('sequencer_zoo_nanodet',helper)
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        self.model=module.NanoDet(str(weights),prob_threshold=.45,backend_id=cv.dnn.DNN_BACKEND_OPENCV,target_id=cv.dnn.DNN_TARGET_CPU)
        self.provenance={'source':'https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet',
                         'license':'Apache-2.0','model_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
                         'helper_sha256':hashlib.sha256(helper.read_bytes()).hexdigest()}
    def __call__(self, frame):
        h,w=frame.shape[:2]; scale=min(416/w,416/h)
        rw,rh=max(1,round(w*scale)),max(1,round(h*scale)); left,top=(416-rw)//2,(416-rh)//2
        rgb=cv.cvtColor(frame,cv.COLOR_BGR2RGB)
        small=cv.resize(rgb,(rw,rh),interpolation=cv.INTER_AREA)
        image=cv.copyMakeBorder(small,top,416-rh-top,left,416-rw-left,cv.BORDER_CONSTANT,value=0)
        found=[]
        self.model.net.setInput(self.model.pre_process(image))
        outputs=self.model.net.forward(self.model.net.getUnconnectedOutLayersNames())
        for p in self.model.post_process(ordered_nanodet_outputs(outputs)):
            box=[float(np.clip((p[0]-left)*w/rw,0,w)),float(np.clip((p[1]-top)*h/rh,0,h)),
                 float(np.clip((p[2]-left)*w/rw,0,w)),float(np.clip((p[3]-top)*h/rh,0,h))]
            label=COCO[int(p[-1])] if 0<=int(p[-1])<len(COCO) else 'unknown'
            if box[2]-box[0]>=8 and box[3]-box[1]>=8:
                found.append({'box':box,'label':label,'score':float(p[-2])})
        return sorted(found,key=lambda x:x['score'],reverse=True)[:10]

class LatestDetector:
    """One inference owner, one waiting frame, one result; never an unbounded backlog."""
    def __init__(self, detector):
        self.detector=detector; self.inputs=queue.Queue(1); self.outputs=queue.Queue(1)
        self.stop=threading.Event(); self.replaced=0; self.completed=0; self.errors=[]; self.times=[]
        self.thread=threading.Thread(target=self.run,name='cpu-semantic-detector',daemon=True); self.thread.start()
    def submit(self, frame, timestamp, segment):
        self.replaced+=put_latest(self.inputs,(frame.copy(),timestamp,segment))
    def run(self):
        while not self.stop.is_set():
            try: frame,ts,segment=self.inputs.get(timeout=.1)
            except queue.Empty: continue
            start=time.perf_counter()
            try:
                result=self.detector(frame); self.completed+=1
                self.times.append((time.perf_counter()-start)*1000)
                put_latest(self.outputs,{'timestamp':ts,'segment':segment,'detections':result})
            except Exception as exc:
                self.errors.append(f'{type(exc).__name__}: {exc}'); self.stop.set()
    def poll(self):
        try: return self.outputs.get_nowait()
        except queue.Empty: return None
    def close(self):
        self.stop.set(); self.thread.join(timeout=10)
        if self.thread.is_alive(): raise RuntimeError('Detector did not stop within 10 seconds')

@dataclass
class Track:
    id: int
    label: str
    box: list
    detected_at: float
    position_at: float
    score: float
    history: deque=field(default_factory=lambda:deque(maxlen=32))
    residual: tuple|None=None
    confidence: float=0.0
    growth: float|None=None
    turn: float|None=None

class InstructionPolicy:
    """Compiled procedural instructions, NOT trained neural/LLM distillation."""
    def __init__(self, path=None):
        self.rules=json.loads(Path(path or ROOT/'instructions.json').read_text(encoding='utf-8'))['rules']
        self.last=None; self.last_t=-math.inf; self.switches=0
    def choose(self, facts, timestamp):
        selected=next((r for r in self.rules if all(facts.get(k) is True for k in r['when'])),self.rules[-1])
        name=selected['instruction']
        # Urgent calibrated alerts/reset win immediately; other policies hold for200ms.
        if self.last and name!=self.last['instruction'] and timestamp-self.last_t<.2 and not selected.get('urgent',False):
            selected=self.last
        if not self.last or selected['instruction']!=self.last['instruction']:
            self.switches+=1; self.last_t=timestamp
        self.last=selected
        return {'instruction':selected['instruction'],'description':selected['description'],
                'execution':'suggestion_only','policy_type':'compiled_procedural_rules','trained_student':False}

class Sequencer:
    def __init__(self, width=320, strategy_hz=5, max_gap=.5):
        if width<80 or strategy_hz<=0 or max_gap<=0: raise ValueError('Invalid rates or dimensions')
        cv.setNumThreads(1); cv.ocl.setUseOpenCL(False)
        self.width=width; self.strategy_period=1/strategy_hz; self.max_gap=max_gap
        self.gray=None; self.points=None; self.groups=None; self.timestamp=None
        self.tracks={}; self.next_id=1; self.segment=0; self.frames=0
        self.transforms=deque(maxlen=96); self.events=deque(maxlen=64); self.event_clock={}
        self.last_strategy=-math.inf; self.last_state=None; self.policy=InstructionPolicy()
        self.strategy_updates=0; self.detection_results_accepted=0; self.detection_results_rejected=0
        self.scene_description='Acquiring scene evidence.'
    def event(self,name,ts,**data):
        key=(name,data.get('track_id'))
        if ts-self.event_clock.get(key,-math.inf)<.3:return
        self.event_clock[key]=ts; self.events.append({'event':name,'timestamp':ts,**data})
        if len(self.event_clock)>256:self.event_clock={k:v for k,v in self.event_clock.items() if ts-v<5}
    def reset(self, ts, reason):
        self.gray=None; self.points=None; self.groups=None; self.tracks.clear(); self.transforms.clear()
        self.segment+=1; self.event('sequence_reset',ts,reason=reason)
    def seed(self, gray):
        points=[]; groups=[]; mask=np.zeros(gray.shape,np.uint8)
        h,w=gray.shape; mask[round(.12*h):round(.86*h),round(.03*w):round(.97*w)]=255
        for track in self.tracks.values():
            x1,y1,x2,y2=np.rint(track.box).astype(int); roi=np.zeros(gray.shape,np.uint8)
            roi[max(0,y1):min(h,y2),max(0,x1):min(w,x2)]=255
            p=cv.goodFeaturesToTrack(gray,8,.02,3,mask=roi)
            if p is not None:points.append(p); groups.extend([track.id]*len(p))
            mask[max(0,y1):min(h,y2),max(0,x1):min(w,x2)]=0
        p=cv.goodFeaturesToTrack(gray,64,.02,6,mask=mask)
        if p is not None:points.append(p); groups.extend([0]*len(p))
        self.points=np.concatenate(points).astype(np.float32) if points else None
        self.groups=np.array(groups,dtype=np.int32)
    def accept_detections(self, result, ts, shape):
        if result is None:return False
        age=ts-result['timestamp']; h,w=shape
        if result['segment']!=self.segment or age<0 or age>.6:
            self.detection_results_rejected+=1; return False
        transforms=[m for t,m in self.transforms if t>result['timestamp']]
        available=set(self.tracks); fresh=[]
        for d in result['detections']:
            box=d['box']
            for m in transforms:box=transform_box(box,m,w,h)
            if box[2]-box[0]<3 or box[3]-box[1]<3:continue
            candidates=[(iou(box,self.tracks[i].box),i) for i in available if self.tracks[i].label==d['label']]
            score,tid=max(candidates,default=(0,None))
            if score>=.25:
                available.remove(tid); track=self.tracks[tid]
                track.box=box;track.detected_at=result['timestamp'];track.position_at=ts;track.score=d['score']
                # Camera-only delayed propagation does not prove independent object motion.
                track.confidence=0.0
            else:
                tid=self.next_id;self.next_id+=1
                track=Track(tid,d['label'],box,result['timestamp'],ts,d['score']);self.tracks[tid]=track
                self.event('object_acquired',ts,track_id=tid,label=d['label'])
            fresh.append(tid)
        self.detection_results_accepted+=1; return bool(fresh)
    def process(self, frame, ts, detection=None, calibrated=None):
        if not isinstance(frame,np.ndarray) or frame.dtype!=np.uint8 or frame.ndim!=3 or frame.shape[2]!=3 or min(frame.shape[:2])<8:
            raise ValueError('Expected uint8 BGR frame')
        if not math.isfinite(ts) or (self.timestamp is not None and ts<=self.timestamp):raise ValueError('Timestamps must be finite and strictly increasing')
        begin=time.perf_counter();h,w=frame.shape[:2]; target_h=round(h*self.width/w)
        gray=cv.cvtColor(cv.resize(frame,(self.width,target_h),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
        dt=None if self.timestamp is None else ts-self.timestamp; reset=False
        if self.gray is not None and (self.gray.shape!=gray.shape or dt>self.max_gap):
            self.reset(ts,'frame_gap_or_resolution_change');reset=True
        if self.gray is not None and float(np.mean(cv.absdiff(gray,self.gray)>45))>.62:
            self.reset(ts,'large_visual_transition');reset=True
        camera={'status':'unknown','dx':None,'dy':None,'rotation_degrees':None,'scale':None,'fit_fraction':0.0}
        if self.gray is not None and self.points is not None and len(self.points)>=4:
            params=dict(winSize=(15,15),maxLevel=2,criteria=(cv.TERM_CRITERIA_COUNT|cv.TERM_CRITERIA_EPS,12,.03))
            new,ok,err=cv.calcOpticalFlowPyrLK(self.gray,gray,self.points,None,**params)
            if new is not None:
                back,bok,_=cv.calcOpticalFlowPyrLK(gray,self.gray,np.nan_to_num(new),None,**params)
                if back is not None:
                    old=self.points.reshape(-1,2); new=new.reshape(-1,2)
                    valid=(ok.ravel()==1)&(bok.ravel()==1)&np.isfinite(new).all(axis=1)&np.isfinite(back.reshape(-1,2)).all(axis=1)
                    valid&=(np.linalg.norm(back.reshape(-1,2)-old,axis=1)<1.5)&(err.ravel()<35)
                    valid&=(new[:,0]>=0)&(new[:,0]<gray.shape[1])&(new[:,1]>=0)&(new[:,1]<gray.shape[0])
                    bg=valid&(self.groups==0); matrix=None
                    if bg.sum()>=8:
                        matrix,inliers=cv.estimateAffinePartial2D(old[bg],new[bg],method=cv.RANSAC,ransacReprojThreshold=1.5,maxIters=50,confidence=.95,refineIters=5)
                        if matrix is not None and np.isfinite(matrix).all():
                            fit=float(inliers.mean());scale=float(math.hypot(matrix[0,0],matrix[1,0]));angle=math.degrees(math.atan2(matrix[1,0],matrix[0,0]))
                            if fit>=.45 and .8<scale<1.25:
                                camera={'status':'estimated_screen_transform','dx':float(matrix[0,2]),'dy':float(matrix[1,2]),'rotation_degrees':angle,'scale':scale,'fit_fraction':fit}
                                self.transforms.append((ts,matrix.copy()))
                            else:matrix=None
                    for tid,track in list(self.tracks.items()):
                        chosen=valid&(self.groups==tid)
                        if chosen.sum()<3:
                            track.confidence=0.0
                            if matrix is not None:track.box=transform_box(track.box,matrix,gray.shape[1],gray.shape[0])
                            continue
                        delta=np.median(new[chosen]-old[chosen],axis=0)
                        box=track.box; track.box=[box[0]+float(delta[0]),box[1]+float(delta[1]),box[2]+float(delta[0]),box[3]+float(delta[1])]
                        track.position_at=ts;track.confidence=float(chosen.sum()/max(1,(self.groups==tid).sum()))
                        residual=None if matrix is None else np.median(new[chosen]-(old[chosen] @ matrix[:,:2].T+matrix[:,2]),axis=0)/dt
                        previous=track.residual;track.residual=None if residual is None else tuple(float(v) for v in residual)
                        if previous is not None and residual is not None and np.linalg.norm(previous)>8 and np.linalg.norm(residual)>8:
                            turn=math.degrees(math.atan2(previous[0]*residual[1]-previous[1]*residual[0],np.dot(previous,residual)))
                            track.turn=turn
                            if abs(turn)>35:self.event('screen_direction_changed',ts,track_id=tid,degrees=turn)
                        a=old[chosen];b=new[chosen]
                        ra=np.median(np.linalg.norm(a-np.median(a,axis=0),axis=1)); rb=np.median(np.linalg.norm(b-np.median(b,axis=0),axis=1))
                        track.growth=math.log(rb/ra)/dt if ra>2 and rb>2 else None
                        if track.growth is not None and abs(track.growth)>.3:self.event('feature_extent_changed',ts,track_id=tid,log_rate=track.growth)
                        cx,cy=(track.box[0]+track.box[2])/2,(track.box[1]+track.box[3])/2
                        # Keep ~6 seconds at5Hz, while flow/turn updates remain per source frame.
                        if not track.history or ts-track.history[-1][0]>=.2-1e-6:
                            track.history.append([round(ts,4),round(cx,3),round(cy,3)])
                    self.points=new[valid].reshape(-1,1,2).astype(np.float32);self.groups=self.groups[valid]
        # Detector frame was resized to tracking coordinates by the caller.
        reseed=self.accept_detections(detection,ts,gray.shape)
        for tid,track in list(self.tracks.items()):
            if ts-track.detected_at>1.0:
                self.event('object_expired',ts,track_id=tid);del self.tracks[tid];reseed=True
        if reseed or self.points is None or len(self.points)<24 or self.frames%8==0:self.seed(gray)
        self.gray=gray;self.timestamp=ts;self.frames+=1
        entities=[]
        for track in self.tracks.values():
            cx,cy=(track.box[0]+track.box[2])/2,(track.box[1]+track.box[3])/2
            v=track.residual;closing=None;miss=None;closest_t=None
            if v is not None and track.confidence>=.4:
                offset=np.array([cx-gray.shape[1]/2,cy-gray.shape[0]/2]);speed=float(np.dot(v,v))
                if speed>4:
                    closest_t=float(-np.dot(offset,v)/speed);miss=float(np.linalg.norm(offset+np.array(v)*max(0,closest_t)))
                    closing=bool(0<closest_t<2 and miss<20)
            entities.append({'track_id':track.id,'label':track.label,'role':'unknown','box':track.box,
                             'detection_age_seconds':round(ts-track.detected_at,4),'flow_confidence':track.confidence,
                             'motion_px_per_second':v,'feature_extent_log_rate':track.growth,'curve_turn_degrees':track.turn,
                             'center_closing':closing,'closest_approach_seconds':closest_t,'predicted_screen_miss_px':miss,
                             'aim_at_player':'unknown','world_distance':'unknown','trajectory_screen_pixels':list(track.history)})
        strategy=None;policy_ms=0.0
        if ts-self.last_strategy>=self.strategy_period-1e-6 or reset:
            policy_start=time.perf_counter(); calibrated=calibrated or {}
            facts={'reset':reset,'combat_confirmed':calibrated.get('alert')=='combat','blocked_confirmed':calibrated.get('blocked') is True,
                   'cover_confirmed':calibrated.get('cover') is True,'center_closing':any(e['center_closing'] is True for e in entities),
                   'person_visible':any(e['label']=='person' for e in entities),'goal_known':calibrated.get('goal_known') is True}
            strategy=self.policy.choose(facts,ts);self.last_strategy=ts;self.strategy_updates+=1
            geometry=cv.Canny(gray,45,110); center=geometry[round(.5*gray.shape[0]):round(.9*gray.shape[0]),round(.35*gray.shape[1]):round(.65*gray.shape[1])]
            strategy['central_edge_density']=float(np.mean(center>0));strategy['walkable']='unknown'
            strategy['cover_candidates']=[e['track_id'] for e in entities if e['label'] in ('bench','chair','couch','dining_table')]
            strategy['cover_protection']='unknown'
            names=Counter(e['label'] for e in entities)
            parts=[', '.join(f'{n} {label} candidate'+('s' if n!=1 else '') for label,n in sorted(names.items()))+'.' if names else 'No confirmed object tracks.']
            if camera['status']=='estimated_screen_transform':
                parts.append(f"Image transform dx={camera['dx']:.1f}px, dy={camera['dy']:.1f}px, scale={camera['scale']:.3f}.")
            closing=[str(e['track_id']) for e in entities if e['center_closing'] is True]
            if closing:parts.append('Track '+', '.join(closing)+' screen paths close on the image center.')
            parts.append('Roles, enemy aim, walkability and usable cover are unverified.')
            self.scene_description=' '.join(parts)
            policy_ms=(time.perf_counter()-policy_start)*1000
        state={'schema_version':1,'timestamp':ts,'sequence_id':self.segment,'camera':camera,'entities':entities,
               'strategy':strategy,'events':[e for e in self.events if ts-e['timestamp']<.6],
               'scene_description':self.scene_description,'strategy_updated':strategy is not None,
               'coordinate_space':f'screen_pixels_{gray.shape[1]}x{gray.shape[0]}','map_type':'screen_sequence_memory_not_3D_map',
               'detector_enabled':False,'trained_distilled_model':False,'game_inputs_executed':False,
               'motion_and_state_ms':(time.perf_counter()-begin)*1000,'strategy_ms':policy_ms}
        self.last_state=state;return state

def percentiles(values):
    return {'count':len(values),'mean_ms':float(np.mean(values)),'median_ms':float(np.median(values)),
            'p95_ms':float(np.percentile(values,95)),'max_ms':float(max(values))} if values else None

def replay(args):
    cv.setNumThreads(1);cv.ocl.setUseOpenCL(False)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    seq=Sequencer(args.width,args.strategy_hz);worker=None;cap=None;fps=None;decoder_threads=None
    motions=[];decisions=[];decode=[];freshness=[];events=Counter();requests=0;deadline_misses=0;next_detector=0.0
    wall=time.perf_counter();cpu=time.process_time();index=0;error=None;model_load_ms=None
    try:
        if args.detect and not args.pace:
            raise ValueError('Use --pace with asynchronous detection so freshness has real-time meaning')
        # N_THREADS is an open-only FFmpeg property; cap.set() after opening was ineffective.
        cap=cv.VideoCapture(str(args.video),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
        if not cap.isOpened():raise FileNotFoundError(args.video)
        fps=float(cap.get(cv.CAP_PROP_FPS));decoder_threads=cap.get(cv.CAP_PROP_N_THREADS)
        if not math.isfinite(fps) or fps<=0:raise ValueError('Invalid source FPS')
        if args.detect:
            load_start=time.perf_counter();detector=NanoDetector(args.model_dir)
            model_load_ms=(time.perf_counter()-load_start)*1000;worker=LatestDetector(detector)
        wall=time.perf_counter();cpu=time.process_time()
        with (out/'states.jsonl').open('w',encoding='utf-8') as stream:
            while index<args.max_frames:
                if worker and worker.errors:raise RuntimeError('Semantic worker failed: '+worker.errors[-1])
                tick=time.perf_counter();ok,frame=cap.read();decoded=time.perf_counter()
                if not ok:break
                ts=index/fps
                if args.pace:
                    delay=wall+ts-time.perf_counter()
                    if delay>0:time.sleep(delay)
                small=cv.resize(frame,(args.width,round(frame.shape[0]*args.width/frame.shape[1])),interpolation=cv.INTER_AREA)
                result=worker.poll() if worker else None
                state=seq.process(small,ts,result)
                if result is not None and result['segment']==seq.segment and 0<=ts-result['timestamp']<=.6:
                    freshness.append((ts-result['timestamp'])*1000)
                if worker and ts>=next_detector-1e-7:
                    worker.submit(small,ts,seq.segment);requests+=1;next_detector+=1/args.semantic_hz
                state['detector_enabled']=worker is not None
                motions.append(state['motion_and_state_ms']);decode.append((decoded-tick)*1000)
                if state['strategy']:
                    decisions.append(state['strategy_ms']);stream.write(json.dumps(state,allow_nan=False)+'\n')
                    events.update(e['event'] for e in state['events'])
                if args.pace and time.perf_counter()>wall+(index+1)/fps:deadline_misses+=1
                index+=1
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    finally:
        if cap is not None:cap.release()
        if worker:
            try:worker.close()
            except Exception as exc:error=(error+'; ' if error else '')+f'{type(exc).__name__}: {exc}'
            if worker.errors and error is None:error='Semantic worker failed: '+worker.errors[-1]
        elapsed=time.perf_counter()-wall;cpu_seconds=time.process_time()-cpu
        summary={'source':str(Path(args.video).resolve()),'source_fps':fps,'source_frames_processed':index,
                 'source_seconds':index/fps if fps and fps>0 else None,'tracking_width':args.width,
                 'wall_seconds':elapsed,'cpu_seconds_all_threads':cpu_seconds,
                 'paced':args.pace,'measured_wall_fps':index/elapsed,'opencv_threads':cv.getNumThreads(),
                 'opencv_version':cv.__version__,'numpy_version':np.__version__,
                 'decoder_threads_reported':decoder_threads,'python_processing_threads':2 if worker else 1,'gpu_used':False,
                 'motion_and_state':percentiles(motions),'decode':percentiles(decode),'strategy':percentiles(decisions),
                 'strategy_updates':seq.strategy_updates,'strategy_target_hz':args.strategy_hz,
                 'detector_target_hz':args.semantic_hz if args.detect else None,'detector_requests':requests,
                 'detector_completed':worker.completed if worker else 0,'detector_queue_replaced':worker.replaced if worker else 0,
                 'detector_latency':percentiles(worker.times) if worker else None,'detector_model_load_ms':model_load_ms,
                 'accepted_detection_age':percentiles(freshness),
                 'detector_result_accepts':seq.detection_results_accepted,'detector_result_rejects':seq.detection_results_rejected,
                 'detector_errors':worker.errors if worker else [],'detector_stopped':not worker or not worker.thread.is_alive(),
                 'frames_late_for_source_deadline':deadline_misses,'sequence_resets':seq.segment,'event_observation_counts':dict(events),
                 'last_state':seq.last_state,'trained_distilled_model':False,'controls_executed':False,
                 'semantic_accuracy_validated':False,'error':error,
                 'measurement_scope':'Recorded replay. Model load excluded, shutdown included. No active-game contention, display, screen capture, or LLM. 100-FPS input not tested; clip is ~60FPS.',
                 'model_provenance':worker.detector.provenance if worker else None}
        save_json(out/'benchmark.json',summary)
        print(json.dumps({k:v for k,v in summary.items() if k not in ('last_state','model_provenance')},indent=2))
    if error:raise RuntimeError(error)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path,required=True,help='Your own lawfully obtained local video');parser.add_argument('--out',type=Path,default=ROOT/'runs'/'motion')
    parser.add_argument('--width',type=int,default=320);parser.add_argument('--strategy-hz',type=float,default=5)
    parser.add_argument('--semantic-hz',type=float,default=5);parser.add_argument('--detect',action='store_true');parser.add_argument('--pace',action='store_true')
    parser.add_argument('--model-dir',type=Path,default=DEFAULT_MODEL);parser.add_argument('--max-frames',type=int,default=900)
    args=parser.parse_args()
    if args.max_frames<=0 or args.semantic_hz<=0:parser.error('Rates and max frames must be positive')
    replay(args)
if __name__=='__main__':main()

import unittest, time, json, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import cv2 as cv
from sequencer import Sequencer, InstructionPolicy, LatestDetector, transform_box, ordered_nanodet_outputs, replay

def fixture():
    rng=np.random.default_rng(77)
    a=rng.integers(0,255,(180,320),dtype=np.uint8)
    a=cv.GaussianBlur(a,(3,3),0)
    return cv.cvtColor(a,cv.COLOR_GRAY2BGR)

class Tests(unittest.TestCase):
    def test_camera_translation(self):
        a=fixture();b=cv.warpAffine(a,np.array([[1,0,3],[0,1,2]],np.float32),(320,180))
        s=Sequencer();s.process(a,0);r=s.process(b,1/60)
        self.assertEqual(r['camera']['status'],'estimated_screen_transform')
        self.assertAlmostEqual(r['camera']['dx'],3,delta=.6);self.assertAlmostEqual(r['camera']['dy'],2,delta=.6)
    def test_time_rejected(self):
        s=Sequencer();s.process(fixture(),0)
        for t in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):s.process(fixture(),t)
    def test_gap_resets_identity(self):
        s=Sequencer();s.process(fixture(),0)
        s.process(fixture(),.1,{'timestamp':.1,'segment':0,'detections':[{'box':[50,50,100,150],'label':'person','score':.8}]})
        self.assertEqual(len(s.tracks),1)
        r=s.process(fixture(),1)
        self.assertEqual(r['sequence_id'],1);self.assertEqual(len(r['entities']),0)
        self.assertEqual(r['strategy']['instruction'],'reacquire_scene')
    def test_stale_or_wrong_sequence_rejected(self):
        s=Sequencer()
        for r in ({'timestamp':0,'segment':0,'detections':[]},{'timestamp':1,'segment':5,'detections':[]}):
            s.accept_detections(r,1,(180,320))
        self.assertEqual(s.detection_results_rejected,2)
    def test_unknown_is_not_safe_or_enemy(self):
        s=Sequencer();r=s.process(fixture(),0,{'timestamp':0,'segment':0,'detections':[{'box':[50,50,100,150],'label':'person','score':.8}]})
        e=r['entities'][0]
        self.assertEqual(e['role'],'unknown');self.assertEqual(e['aim_at_player'],'unknown')
        self.assertEqual(r['strategy']['walkable'],'unknown');self.assertFalse(r['game_inputs_executed'])
    def test_policy_only_accepts_explicit_evidence(self):
        p=InstructionPolicy();self.assertEqual(p.choose({'combat_confirmed':None},0)['instruction'],'observe_and_build_sequence')
        self.assertEqual(p.choose({'combat_confirmed':True},.01)['instruction'],'reduce_exposure')
    def test_bounded_detector_and_cleanup(self):
        def f(image):time.sleep(.025);return []
        w=LatestDetector(f)
        for i in range(50):w.submit(fixture(),i/60,0)
        self.assertLessEqual(w.inputs.qsize(),1);self.assertGreater(w.replaced,0)
        w.close();self.assertFalse(w.thread.is_alive())
    def test_input_validation(self):
        with self.assertRaises(ValueError):Sequencer().process(np.zeros((10,10),np.uint8),0)
    def test_transform_bounds(self):
        box=transform_box([0,0,20,20],np.array([[1,0,-5],[0,1,8]]),(30),(30))
        self.assertEqual(box,[0.,8.,15.,28.])
    def test_nanodet_opencv5_grouped_heads(self):
        cls=[np.zeros((1,n,80),np.float32) for n in (2704,676,169)]
        reg=[np.zeros((1,n,32),np.float32) for n in (2704,676,169)]
        ordered=ordered_nanodet_outputs(cls+reg)
        self.assertEqual([a.shape[1:] for a in ordered],[(2704,80),(2704,32),(676,80),(676,32),(169,80),(169,32)])
        for i in range(3):self.assertIs(ordered[i*2],cls[i]);self.assertIs(ordered[i*2+1],reg[i])
    def test_nanodet_bad_heads_rejected(self):
        with self.assertRaises(ValueError):ordered_nanodet_outputs([np.zeros((1,100,80),np.float32)])
    def test_policy_hysteresis_and_urgent_override(self):
        p=InstructionPolicy();p.choose({},0)
        self.assertEqual(p.choose({'person_visible':True},.1)['instruction'],'observe_and_build_sequence')
        self.assertEqual(p.choose({'person_visible':True},.21)['instruction'],'maintain_person_tracks')
        self.assertEqual(p.choose({'combat_confirmed':True},.22)['instruction'],'reduce_exposure')
    def test_entity_ttl(self):
        s=Sequencer();a=fixture()
        s.process(a,0,{'timestamp':0,'segment':0,'detections':[{'box':[50,50,100,150],'label':'person','score':.8}]})
        for i in range(1,12):r=s.process(a,i/10)
        self.assertEqual(len(r['entities']),0)
    def test_delayed_box_camera_projection(self):
        s=Sequencer();s.transforms.append((.1,np.array([[1,0,3],[0,1,4]],np.float32)))
        s.accept_detections({'timestamp':0,'segment':0,'detections':[{'box':[50,50,100,150],'label':'person','score':.8}]},.1,(180,320))
        self.assertEqual(s.tracks[1].box,[53.,54.,103.,154.])
    def test_future_detection_rejected(self):
        s=Sequencer();s.accept_detections({'timestamp':2,'segment':0,'detections':[]},1,(180,320))
        self.assertEqual(s.detection_results_rejected,1)
    def test_visual_cut(self):
        s=Sequencer();s.process(np.zeros((180,320,3),np.uint8),0)
        r=s.process(np.full((180,320,3),255,np.uint8),.1)
        self.assertEqual(r['sequence_id'],1)
    def test_independent_motion_and_curve(self):
        bg=fixture();obj=fixture()[10:50,10:50].copy()
        def frame(x,y):
            a=bg.copy();a[y:y+40,x:x+40]=obj;return a
        s=Sequencer();s.process(frame(80,60),0,{'timestamp':0,'segment':0,'detections':[{'box':[80,60,120,100],'label':'person','score':.8}]})
        r=s.process(frame(85,60),.02);e=r['entities'][0]
        self.assertGreater(e['flow_confidence'],.4);self.assertAlmostEqual(e['motion_px_per_second'][0],250,delta=30)
        self.assertTrue(e['center_closing']);self.assertEqual(e['aim_at_player'],'unknown')
        r=s.process(frame(85,65),.04);self.assertGreater(abs(r['entities'][0]['curve_turn_degrees']),45)
        json.dumps(r,allow_nan=False)
    def test_scene_description_and_strategy_tick(self):
        s=Sequencer();a=fixture()
        r=s.process(a,0,{'timestamp':0,'segment':0,'detections':[{'box':[50,50,100,150],'label':'person','score':.8}]})
        self.assertIn('1 person candidate',r['scene_description']);self.assertIn('unverified',r['scene_description'])
        self.assertTrue(r['strategy_updated']);r=s.process(a,.05);self.assertFalse(r['strategy_updated'])
        self.assertIn('1 person candidate',r['scene_description'])
    def test_trajectory_memory_sampled_not_every_frame(self):
        s=Sequencer();a=fixture()
        for i in range(100):
            t=i/100
            r=s.process(a,t,{'timestamp':t,'segment':0,'detections':[{'box':[50,50,100,150],'label':'person','score':.8}]})
        history=r['entities'][0]['trajectory_screen_pixels']
        self.assertGreaterEqual(len(history),4);self.assertLessEqual(len(history),6)
    def test_failed_model_startup_preserves_report_and_releases_video(self):
        class Capture:
            released=False
            def isOpened(self):return True
            def get(self,prop):return 60 if prop==cv.CAP_PROP_FPS else 1
            def release(self):self.released=True
        cap=Capture()
        with tempfile.TemporaryDirectory() as folder, patch('sequencer.cv.VideoCapture',return_value=cap), patch('sequencer.NanoDetector',side_effect=FileNotFoundError('missing model')):
            args=SimpleNamespace(video=Path('unused.mp4'),out=Path(folder),width=320,strategy_hz=5,semantic_hz=5,detect=True,pace=True,model_dir=Path(folder),max_frames=1)
            with self.assertRaises(RuntimeError),patch('builtins.print'):replay(args)
            report=json.loads((Path(folder)/'benchmark.json').read_text())
            self.assertIn('missing model',report['error']);self.assertTrue(cap.released);self.assertEqual(report['source_frames_processed'],0)
if __name__=='__main__':unittest.main(verbosity=2)

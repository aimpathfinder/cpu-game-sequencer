"""Generate original synthetic test input. This is not gameplay or accuracy evidence."""
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('runs/synthetic-demo.avi'))
    parser.add_argument('--frames',type=int,default=120)
    args=parser.parse_args()
    if args.frames<2:parser.error('At least two frames are required')
    cv.setNumThreads(1);args.out.parent.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42)
    background=rng.integers(25,180,(360,640,3),dtype=np.uint8)
    background=cv.GaussianBlur(background,(7,7),0)
    writer=cv.VideoWriter(str(args.out),cv.VideoWriter_fourcc(*'MJPG'),60,(640,360))
    if not writer.isOpened():raise RuntimeError('MJPEG video writer unavailable')
    try:
        for i in range(args.frames):
            matrix=np.array([[1,0,12*np.sin(i/40)],[0,1,5*np.cos(i/50)]],np.float32)
            frame=cv.warpAffine(background,matrix,(640,360),borderMode=cv.BORDER_REFLECT)
            x=round(80+120*i/max(1,args.frames-1));y=round(130+30*np.sin(i/30))
            cv.rectangle(frame,(x,y),(x+45,y+80),(30,190,230),-1)
            writer.write(frame)
    finally:writer.release()
    print(f'Wrote {args.frames} synthetic frames at60FPS to {args.out}')
if __name__=='__main__':main()

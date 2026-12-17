import json,subprocess,sys,unittest
import sequencer

class PublicReleaseTests(unittest.TestCase):
    def test_public_instruction_disclaimer(self):
        data=json.loads((sequencer.ROOT/'instructions.json').read_text())
        self.assertIn('recorded-video',data['instruction_disclaimer'])
        self.assertIn('not trained',data['instruction_disclaimer'])
        self.assertEqual(data['rules'][-1]['when'],[])
    def test_portable_model_and_coco(self):
        self.assertEqual(sequencer.DEFAULT_MODEL,sequencer.ROOT/'models'/'nanodet')
        self.assertEqual(len(sequencer.COCO),80)
        self.assertEqual(sequencer.COCO[35],'baseball_glove')
        self.assertNotIn('C:\\Users\\',(sequencer.ROOT/'sequencer.py').read_text())
    def test_cli_requires_user_video(self):
        p=subprocess.run([sys.executable,str(sequencer.ROOT/'sequencer.py')],capture_output=True,text=True)
        self.assertEqual(p.returncode,2);self.assertIn('--video',p.stderr)
if __name__=='__main__':unittest.main(verbosity=2)

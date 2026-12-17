"""Offline unit/integration smoke tests. Mock AI services; tests do NOT validate live AI quality."""
import os, tempfile, unittest, time
from pathlib import Path
from unittest.mock import patch
import pipeline

class PipelineTests(unittest.TestCase):
    def test_windows(self):
        def score(prompt):
            import json
            items=json.loads(prompt.split('\n',1)[1]);return {'scores':[{'id':i['id'],'score':i['id']%100} for i in items]}
        win=pipeline.choose_windows([{'start':0,'end':10,'text':'test'}],765,call=score)
        self.assertAlmostEqual(sum(b-a for a,b in win),600)
        self.assertEqual(win,sorted(win));self.assertTrue(all(win[i][1]<=win[i+1][0] for i in range(len(win)-1)))
        self.assertEqual(pipeline.choose_windows([],30,call=score),[(0.,30)])
    def test_timestamp(self):self.assertEqual(pipeline.stamp(3661.123),'01:01:01,123')
    def test_remap(self):
        out=pipeline.remap_segments([{'start':30,'end':32,'text':'line'}],[(0,10),(30,40)])
        self.assertEqual(out,[{'start':10,'end':12,'text':'line'}])
    def test_translation_rejects_bad(self):
        with self.assertRaises(RuntimeError):pipeline.translate([{'start':0,'end':1,'text':'Hello'}],lambda *a:None,call=lambda p:{'translations':[{'id':0,'my':'Hello'}]})
    def test_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'input.mp4'
            pipeline.ff('-f','lavfi','-i','color=c=navy:s=320x240:r=25','-f','lavfi','-i','sine=frequency=220:sample_rate=48000','-t','5','-c:v','libx264','-c:a','aac',src)
            cut=pipeline.cut_video(src,[(0,1.5),(3,4.5)],root,lambda *a:None)
            self.assertAlmostEqual(pipeline.duration(cut),3,delta=.25)
            def fake_translate(segs,report):
                for s in segs:s['my']='မင်္ဂလာပါ'
                return segs
            def fake_speak(text,voice,path):pipeline.ff('-f','lavfi','-i','sine=frequency=440','-t','1','-c:a','libmp3lame',path)
            actual_make=pipeline.make_voice
            with patch.object(pipeline,'transcribe',return_value=[{'start':.5,'end':2.5,'text':'Hello'}]),patch.object(pipeline,'translate',side_effect=fake_translate),patch.object(pipeline,'make_voice',side_effect=lambda *a:actual_make(*a,speech=fake_speak)):
                res=pipeline.process(src,root,'full',True,True,'male',lambda *a:None)
            self.assertTrue(res['video'] and res['voice']);self.assertAlmostEqual(res['duration'],5,delta=.3)
            self.assertIn('မင်္ဂလာပါ',(root/'myanmar.srt').read_text());self.assertTrue((root/'myanmar_voice.mp3').stat().st_size>1000)

class APITest(unittest.TestCase):
    def test_auth_upload_status_download_delete(self):
        import server
        with tempfile.TemporaryDirectory() as tmp,patch.object(server,'ROOT',Path(tmp)),patch.object(server,'TOKEN','test-only'),patch.dict(os.environ,{'GEMINI_API_KEY':'fake-key'}):
            def mock_process(source,root,**kwargs):
                (root/'result.mp4').write_bytes(b'test video');(root/'myanmar.srt').write_text('test');return {'video':True,'subtitles':True,'voice':False,'duration':1}
            with patch.object(server,'process',side_effect=mock_process):
                c=server.app.test_client(); h={'Authorization':'Bearer test-only'}
                self.assertEqual(c.post('/jobs',data=b'hi').status_code,401)
                r=c.post('/jobs?mode=full&subs=1&dub=0',data=b'video data',headers=h);self.assertEqual(r.status_code,202);job=r.json['id']
                for _ in range(50):
                    state=c.get('/jobs/'+job,headers=h).json
                    if state['state']=='done':break
                    time.sleep(.02)
                self.assertEqual(state['state'],'done')
                resp=c.get('/jobs/'+job+'/files/video',headers=h);self.assertEqual(resp.data,b'test video');resp.close()
                self.assertEqual(c.delete('/jobs/'+job,headers=h).status_code,200)
                self.assertEqual(c.get('/jobs/'+job,headers=h).status_code,404)
if __name__=='__main__':unittest.main()

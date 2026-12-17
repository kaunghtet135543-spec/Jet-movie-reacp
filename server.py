import os, re, secrets, threading, time, shutil
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from dotenv import load_dotenv
load_dotenv()
from pipeline import process, duration

app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=int(os.getenv('MAX_UPLOAD_MB','500'))*1024*1024
ROOT=Path(os.environ.get('JOB_DIR','jobs')).resolve();ROOT.mkdir(parents=True,exist_ok=True)
MAX_JOBS_PER_DAY=max(1,int(os.getenv('MAX_JOBS_PER_DAY','5')))
MAX_VIDEO_MINUTES=max(1,int(os.getenv('MAX_VIDEO_MINUTES','150')))
JOB_TTL_SECONDS=max(600,int(os.getenv('JOB_TTL_SECONDS','86400')))
DAY_COUNT={'day':'','count':0}
JOBS={};LOCK=threading.Lock();POOL=ThreadPoolExecutor(max_workers=1); SLOTS=threading.BoundedSemaphore(2)
FILES={'video':'result.mp4','subtitles':'myanmar.srt','voice':'myanmar_voice.mp3'}

def prune_expired():
    now=time.time()
    with LOCK:
        expired=[job for job,d in JOBS.items() if d['state'] in ('done','error') and now-d.get('finished',d['created'])>JOB_TTL_SECONDS]
        for job in expired: del JOBS[job]
    for job in expired: shutil.rmtree(ROOT/job,ignore_errors=True)

@app.get('/health')
def health():return jsonify(ok=True,service='Kaung Movie Recap',configured=bool(os.getenv('GEMINI_API_KEY')))

@app.errorhandler(413)
def too_big(_):return jsonify(error='Video exceeds the server upload limit'),413

def update(job,**kw):
    with LOCK:JOBS[job].update(kw)

def work(job,src,options):
    try:
        update(job,state='processing',progress=3,message='စတင်လုပ်ဆောင်နေသည်')
        def report(p,msg):update(job,progress=p,message=msg)
        results=process(src,src.parent,**options,report=report)
        update(job,state='done',progress=100,message='ပြီးပါပြီ',finished=time.time(),**results)
    except Exception as e:
        # Do not log request headers, keys or source dialogue. Remove raw input on failure.
        update(job,state='error',message=str(e)[:1400],finished=time.time())
        src.unlink(missing_ok=True)
    finally:SLOTS.release()

@app.post('/jobs')
def submit():
    mode=request.args.get('mode','recap');voice=request.args.get('voice','female');subs=request.args.get('subs','1')=='1';dub=request.args.get('dub','1')=='1'
    if mode not in ('recap','full') or voice not in ('male','female') or not (subs or dub):return jsonify(error='Invalid output settings'),400
    if not os.getenv('GEMINI_API_KEY'):return jsonify(error='GEMINI_API_KEY missing on server'),503
    if not SLOTS.acquire(blocking=False):return jsonify(error='Server busy; try again after current videos finish'),429
    prune_expired()
    with LOCK:
        today=datetime.now(timezone.utc).date().isoformat()
        if DAY_COUNT['day']!=today: DAY_COUNT.update(day=today,count=0)
        if DAY_COUNT['count']>=MAX_JOBS_PER_DAY:
            SLOTS.release()
            return jsonify(error='Daily server limit reached. Try again tomorrow.'),429
        DAY_COUNT['count']+=1
    # 256-bit random job ID doubles as an unguessable private result link; do not share it.
    job=secrets.token_hex(32);folder=ROOT/job;folder.mkdir();src=folder/'input.video'
    try:
        size=0
        with src.open('wb') as f:
            while True:
                chunk=request.stream.read(1024*1024)
                if not chunk:break
                size+=len(chunk)
                if size>app.config['MAX_CONTENT_LENGTH']:raise ValueError('Video exceeds upload limit')
                f.write(chunk)
        if size==0:raise ValueError('Empty video')
        if duration(src)>MAX_VIDEO_MINUTES*60:raise ValueError(f'Video is longer than {MAX_VIDEO_MINUTES} minutes')
        with LOCK:JOBS[job]={'id':job,'state':'queued','progress':1,'message':'စောင့်ဆိုင်းနေသည်','created':time.time()}
        POOL.submit(work,job,src,{'mode':mode,'subs':subs,'dub':dub,'voice':voice})
        return jsonify(id=job),202
    except Exception as e:
        SLOTS.release(); src.unlink(missing_ok=True)
        try:folder.rmdir()
        except OSError:pass
        return jsonify(error=str(e)[:200]),400

@app.get('/jobs/<job>')
def status(job):
    with LOCK: data=JOBS.get(job);snapshot=dict(data) if data else None
    if snapshot is None:return jsonify(error='Job not found; server may have restarted'),404
    return jsonify(snapshot)

@app.get('/jobs/<job>/files/<kind>')
def download(job,kind):
    with LOCK:data=JOBS.get(job);ready=data and data.get('state')=='done'
    if not ready or kind not in FILES or not re.fullmatch('[a-f0-9]{64}',job):return jsonify(error='File not found'),404
    return send_from_directory(ROOT/job,FILES[kind],as_attachment=True)

@app.delete('/jobs/<job>')
def delete(job):
    with LOCK:
        data=JOBS.get(job)
        if not data:return jsonify(error='Job not found'),404
        if data['state'] not in ('done','error'):return jsonify(error='Processing is still running'),409
        del JOBS[job]
    shutil.rmtree(ROOT/job,ignore_errors=True)
    return jsonify(ok=True)

if __name__=='__main__':
    from waitress import serve
    serve(app,host='0.0.0.0',port=int(os.getenv('PORT','8080')),threads=4,max_request_body_size=app.config['MAX_CONTENT_LENGTH'],channel_timeout=1800)

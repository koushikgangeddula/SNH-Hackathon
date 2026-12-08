const wait = ms => new Promise(resolve => setTimeout(resolve,ms));
function encode(bytes) {
  let s='';
  for(const v of bytes)s+=String.fromCharCode(v);
  return btoa(s);
}
async function withDeadline(promise,ms,late) {
  let expired=false,timer;
  try {
    return await Promise.race([promise.then(value=>{if(expired)late?.(value);return value;}),
      new Promise((_,reject)=>{timer=setTimeout(()=>{expired=true;reject(Error('Timed out'));},ms);})]);
  } finally {clearTimeout(timer);}
}
const stop = stream => stream?.getTracks().forEach(t=>t.stop());
async function audioWindow(ctx,stream) {
  const source=ctx.createMediaStreamSource(stream);
  // A bounded PCM capture. ScriptProcessor remains available on the target Chromium build.
  const node=ctx.createScriptProcessor(1024,1,1);
  const mute=ctx.createGain();mute.gain.value=0;
  source.connect(node);node.connect(mute);mute.connect(ctx.destination);
  const chunks=[];let count=0;
  try {
    await withDeadline(new Promise(resolve=>{node.onaudioprocess=e=>{
      const a=new Float32Array(e.inputBuffer.getChannelData(0));chunks.push(a);count+=a.length;
      if(count>=ctx.sampleRate)resolve();
    };}),2800);
    const buf=new Float32Array(count);let at=0;
    for(const a of chunks){buf.set(a,at);at+=a.length;}
    const pcm=new DataView(new ArrayBuffer(32000));
    for(let i=0;i<16000;i++){
      const j=Math.floor(i*ctx.sampleRate/16000);
      pcm.setInt16(i*2,Math.round(Math.max(-1,Math.min(1,buf[j]))*32767),true);
    }
    return encode(new Uint8Array(pcm.buffer));
  } finally {node.onaudioprocess=null;source.disconnect();node.disconnect();mute.disconnect();}
}
export async function capture(mode,preview,settings,update){
  const events=[],frames=[],motion=[];let camera,mic,ctx,t0,listener;
  const wantedCamera=['both','camera','isl'].includes(mode);
  const wantedMic=['both','audio'].includes(mode);
  async function device(type,constraints) {
    try {
      if(!navigator.mediaDevices)throw Error('HTTPS or localhost required');
      return await withDeadline(navigator.mediaDevices.getUserMedia(constraints),10000,stop);
    } catch(e){events.push(type+' unavailable: '+e.message);return null;}
  }
  try {
    let allowMotion=settings.motion;
    if(allowMotion && typeof window.DeviceMotionEvent?.requestPermission==='function'){
      try {allowMotion=await DeviceMotionEvent.requestPermission()==='granted';}catch{allowMotion=false;}
    }
    if(wantedMic){
      try {ctx=new AudioContext();await ctx.resume();}catch(e){events.push('Audio input unavailable: '+e.message);}
    }
    if(wantedCamera)camera=await device('Camera',{video:{width:320,height:320,facingMode:'user'}});
    if(wantedMic && ctx)mic=await device('Microphone',{audio:{echoCancellation:true},video:false});
    if(camera){
      preview.srcObject=camera;preview.hidden=false;
      await withDeadline(preview.play(),2500);
    }
    t0=performance.now();
    if(allowMotion){
      listener=e=>{
        const a=e.acceleration,r=e.rotationRate;
        if(!a||!r||![a.x,a.y,a.z,r.alpha,r.beta,r.gamma].every(Number.isFinite))return;
        const t=Math.round(performance.now()-t0);
        if(t>4000||motion.length>=128||t<=(motion.at(-1)?.t??-1))return;
        motion.push({t,acceleration:Math.min(200,Math.hypot(a.x,a.y,a.z)),rotation:Math.min(3000,Math.hypot(r.alpha,r.beta,r.gamma))});
      };
      window.addEventListener('devicemotion',listener);
    }
    update('Capturing now…');
    const audio=mic?audioWindow(ctx,mic).catch(e=>{events.push(e.message);return '';}):Promise.resolve('');
    if(camera){
      const c=document.createElement('canvas');c.width=320;c.height=Math.max(16,Math.min(640,Math.round(320*preview.videoHeight/preview.videoWidth)));
      const g=c.getContext('2d');
      for(let i=0;i<12;i++){
        if(settings.drop && [5,6].includes(i)){g.fillStyle='black';g.fillRect(0,0,c.width,c.height);}
        else g.drawImage(preview,0,0,c.width,c.height);
        frames.push({t:Math.round(performance.now()-t0),jpeg:c.toDataURL('image/jpeg',.66).split(',')[1]});
        if(i<11)await wait(mode==='isl'?165:90);
      }
      if(settings.drop)events.push('Demonstration: frames 6 and 7 intentionally masked');
    }
    return {body:{mode:mode==='isl'?'isl':'shortcuts',frames,motion,pcm:await audio,audio_t:0},events};
  } finally {
    window.removeEventListener('devicemotion',listener);stop(camera);stop(mic);
    preview.srcObject=null;preview.hidden=true;if(ctx)await ctx.close();
  }
}

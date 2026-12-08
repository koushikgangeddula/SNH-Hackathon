import {capture} from './capture.js';
const $=id=>document.getElementById(id);
function read(key,fallback){try{return JSON.parse(localStorage.getItem(key))??fallback;}catch{return fallback;}}
let prefs=read('sb-prefs',{}), turns=prefs.save?read('sb-turns',[]):[], candidate=null, editing=null;
const hints={replay:'Runs the model on a held-out Speech Commands recording of “yes”. No sensor permission is needed.',dictate:'Optional English dictation uses your browser speech provider. It may send audio to that provider. Capture starts only when you press the button.',text:'Write a message below.',isl:'Research vocabulary: hello, help, friend. Sign one word during the two-second capture. The end-to-end test abstained on all 12 held-out clips.',camera:'Agreed shortcuts: thumb up = yes, thumb down = no, open palm = stop. Hold one hand steady.',audio:'Say yes, no or stop as capture begins. Other words may be rejected.',both:'Use the gesture and spoken keyword for the same message at the same time. Use separate turns for different speakers.'};
const storage=(k,v)=>{try{localStorage.setItem(k,JSON.stringify(v));}catch{$('status').textContent='Browser storage unavailable; this session remains usable.';}};
function render(){
  $('turns').replaceChildren();$('empty').hidden=turns.length>0;
  for(const [i,r] of turns.entries()){
    const li=document.createElement('li'),s=document.createElement('span');s.textContent=r.text;li.append(s);
    for(const [label,action] of [['Edit',()=>{editing=i;candidate=null;$('draft').value=r.text;$('draft').focus();$('status').textContent='Edit the confirmed message and confirm again.';}],['Speak',()=>{if(window.speechSynthesis){speechSynthesis.cancel();speechSynthesis.speak(new SpeechSynthesisUtterance(r.text));}else $('status').textContent='Speech playback unavailable on this browser.';}]]){
      const b=document.createElement('button');b.textContent=label;b.onclick=action;li.append(b);
    } $('turns').append(li);
  }
  if(prefs.save)storage('sb-turns',turns);
}
function settings(){for(const k of ['large','save','motion','drop'])$(k).checked=!!prefs[k];$('settings').showModal();}
$('preferences').onclick=settings;
function savePreferences(){
  for(const k of ['large','save','motion','drop'])prefs[k]=$(k).checked;
  prefs.seen=true;document.body.classList.toggle('large',prefs.large);storage('sb-prefs',prefs);
  if(!prefs.save)localStorage.removeItem('sb-turns');render();
}
$('settings').querySelector('form').onsubmit=savePreferences;
$('settings').onclose=savePreferences;
function mode(){const v=$('mode').value;$('hint').textContent=hints[v];$('capture').hidden=v==='text';}
$('mode').onchange=mode;
function metrics(r,ms,extras){
  const dl=document.createElement('dl');
  const values=[['Pathway',r.route.join(' + ')||'Clarify / type'],['Turn time',Math.round(ms)+' ms including capture and permissions'],['Server',Math.round(r.server_ms)+' ms'],['Decision score',r.score.toFixed(2)+' / 1 · heuristic'],...Object.entries(r.quality).map(([k,v])=>[k.replace('_',' '),v==null?'Unavailable':v.toFixed(2)]),['Tracking',r.tracking.filter(x=>x.kind==='inferred').length+' inferred wrist samples']];
  for(const [a,b] of values){const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=a;dd.textContent=b;dl.append(dt,dd);}
  $('quality').replaceChildren(dl);
  if(r.tracking.some(v=>v.point)){
    const plot=document.createElement('canvas');plot.width=560;plot.height=220;plot.style.width='100%';
    plot.setAttribute('role','img');plot.setAttribute('aria-label','Wrist locations. Solid dots observed; outlined circles inferred. The trace lists coordinates and reference radii.');
    const g=plot.getContext('2d');g.fillStyle='#f8faf5';g.fillRect(0,0,560,220);
    for(const v of r.tracking.filter(v=>v.point)){
      const [x,y]=v.point;g.beginPath();g.arc(x*560,y*220,v.kind==='observed'?4:8,0,2*Math.PI);
      if(v.kind==='observed'){g.fillStyle='#185848';g.fill();}
      else {g.strokeStyle='#9a590c';g.lineWidth=3;g.stroke();
        g.beginPath();g.ellipse(x*560,y*220,v.reference_radius90*560,v.reference_radius90*220,0,0,2*Math.PI);g.lineWidth=1;g.stroke();}
    }
    const note=document.createElement('p');note.textContent='Wrist positions · filled dots observed, rings inferred. Outer rings show a validation-set error radius.';
    $('quality').append(plot,note);
  }
  $('detail').textContent=JSON.stringify({...r,client_events:extras},null,2);
}
$('capture').onclick=async()=>{
  const button=$('capture');button.disabled=true;$('mode').disabled=true;$('confirm').disabled=true;
  candidate=null;editing=null;const start=performance.now();
  $('detail').textContent='Capture in progress.';$('quality').textContent='Waiting for measurements.';$('status').textContent='Opening selected inputs…';
  const old=$('draft').value;
  try {
    if($('mode').value==='dictate'){
      const API=window.SpeechRecognition||window.webkitSpeechRecognition;
      if(!API)throw Error('Browser dictation unsupported');
      const rec=new API();rec.lang='en-IN';rec.interimResults=false;
      const result=await new Promise((resolve,reject)=>{
        const timer=setTimeout(()=>{rec.abort();reject(Error('Dictation timeout'));},15000);
        rec.onresult=e=>{clearTimeout(timer);resolve(e.results[0][0].transcript);};
        rec.onerror=e=>{clearTimeout(timer);reject(Error(e.error));};
        rec.onend=()=>{clearTimeout(timer);reject(Error('No speech result'));};
        rec.start();
      });
      candidate=result;$('draft').value=result;$('status').textContent='Review the browser transcript before confirming.';
      $('quality').textContent='Browser speech provider · '+Math.round(performance.now()-start)+' ms';
      $('detail').textContent='English (India) requested; no independent confidence or quality measurement.';return;
    }
    let body,events;
    if($('mode').value==='replay'){
      const r=await fetch('/examples/yes.json');if(!r.ok)throw Error('Replay unavailable');
      body=await r.json();events=['Recorded speech fixture · expected word: yes'];
    } else ({body,events}=await capture($('mode').value,$('preview'),prefs,s=>$('status').textContent=s));
    const reply=await fetch('/api/turn',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:AbortSignal.timeout(7000)});
    if(!reply.ok)throw Error('Processing service returned '+reply.status);
    const r=await reply.json();metrics(r,performance.now()-start,events);
    if(r.state==='suggest'){candidate=r.text;$('draft').value=candidate;}
    $('status').textContent=[r.reason,...events,...r.events].join(' · ');
  } catch(e){$('draft').value=old;$('quality').textContent='Processing unavailable.';$('detail').textContent=e.message;$('status').textContent='Capture unavailable. Type your message or retry. '+e.message;}
  finally {button.disabled=false;$('mode').disabled=false;$('confirm').disabled=false;}
};
$('confirm').onclick=()=>{
  const text=$('draft').value.trim();if(!text){$('status').textContent='Enter a message first.';return;}
  const entry={text,at:new Date().toISOString(),source:editing!==null?'correction':candidate===text?'confirmed suggestion':'user text'};
  if(editing!==null)turns[editing]=entry;else turns.push(entry);
  editing=null;candidate=null;$('draft').value='';$('status').textContent='Message confirmed.';render();
};
$('clear').onclick=()=>{turns=[];editing=null;candidate=null;$('draft').value='';localStorage.removeItem('sb-turns');render();$('status').textContent='Conversation cleared.';};
document.body.classList.toggle('large',!!prefs.large);mode();render();if(!prefs.seen)settings();
if('serviceWorker' in navigator)navigator.serviceWorker.register('/sw.js').catch(()=>{});

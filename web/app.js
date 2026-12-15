(function(){
'use strict';
const $=id=>document.getElementById(id);
const esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let D=null, busy=false;

/* ---------- звук: два канала, «me» — микрофон, «them» — вкладка с созвоном ---------- */
const AU={gen:0,ctx:null,on:false,send:false,me:null,them:null,tab:'none',tabLabel:'',micLabel:'',mic:'off',level:{me:0,them:0},speech:{me:0,them:0},
          tabSince:0,zero:0,retry:0,ended:0,room:false,suspended:false,err:''};
const MIC={echoCancellation:true,noiseSuppression:true,autoGainControl:true};
const TAB_AUDIO={echoCancellation:false,noiseSuppression:false,autoGainControl:false,suppressLocalAudioPlayback:false};
const SPEECH=0.012, SILENT_SEC=Number(new URLSearchParams(location.search).get('silent'))||30;   /* ?silent=N — для проверок */
const WORKLET="class Cap extends AudioWorkletProcessor{process(i){var c=i[0]; if(c&&c.length&&c[0].length){var n=c[0].length,k=c.length,o=new Float32Array(n); for(var j=0;j<k;j++){var a=c[j]; for(var s=0;s<n;s++) o[s]+=a[s]/k} this.port.postMessage(o)} return true}} registerProcessor('cap',Cap);";

async function ensureCtx(){
  if(!AU.ctx){
    AU.ctx=new (window.AudioContext||window.webkitAudioContext)({sampleRate:16000});
    await AU.ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET],{type:'application/javascript'})));
  }
  if(AU.ctx.state!=='running'){ try{await AU.ctx.resume()}catch(e){} }
  AU.suspended=AU.ctx.state!=='running';
}
function hook(stream,src){
  const node=new AudioWorkletNode(AU.ctx,'cap',{numberOfOutputs:1}), mute=AU.ctx.createGain(), from=AU.ctx.createMediaStreamSource(stream); mute.gain.value=0;
  from.connect(node); node.connect(mute); mute.connect(AU.ctx.destination);
  let buf=[], n=0, pending=0, chain=Promise.resolve(), dead=false; const ratio=AU.ctx.sampleRate/16000;
  const h={stream,close(){dead=true; try{from.disconnect(); node.disconnect(); mute.disconnect()}catch(e){} stream.getTracks().forEach(t=>t.stop())}};
  node.port.onmessage=e=>{
    let a=e.data; if(dead) return;
    if(ratio!==1){const m=Math.floor(a.length/ratio), b=new Float32Array(m); for(let k=0;k<m;k++) b[k]=a[Math.floor(k*ratio)]; a=b}
    buf.push(a); n+=a.length; if(n<4000) return;                       /* 0,25 с */
    const pcm=new Int16Array(n); let o=0, sq=0;
    buf.forEach(x=>{for(let i=0;i<x.length;i++){const v=Math.max(-1,Math.min(1,x[i])); sq+=v*v; pcm[o++]=v<0?v*32768:v*32767}});
    buf=[]; n=0; const rms=Math.sqrt(sq/pcm.length); AU.level[src]=rms; if(rms>(src==='me'?SPEECH:SPEECH/4)) AU.speech[src]=Date.now();
    if(src==='me') micWatch(sq===0,pcm.length);
    if(!AU.send) return;
    if(pending>=8) return;
    pending++;
    chain=chain.then(()=>fetch('/api/audio?src='+src,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:pcm.buffer,signal:AbortSignal.timeout(10000)}))
      .catch(()=>{}).finally(()=>{pending--});
  };
  return h;
}
async function openMic(){
  const gen=AU.gen;
  try{
    const mic=FAKEMIC?await fakeMic():await navigator.mediaDevices.getUserMedia({audio:MIC});
    if(gen!==AU.gen){ mic.getTracks().forEach(t=>t.stop()); return false }   /* встречу закончили, пока открывался микрофон */
    await ensureCtx();
    const old=AU.me; AU.me=hook(mic,'me'); if(old) old.close();
    AU.micAt=Date.now();
    const t=mic.getAudioTracks()[0]; AU.micLabel=(t&&t.label||'').replace(/^(Default|По умолчанию) - /,''); AU.mic='on'; AU.zero=0;
    if(t) t.onended=()=>{ if(AU.on&&AU.ended++<3) openMic() };        /* гарнитуру отключили — берём ту, что стала основной */
    return true;
  }catch(e){ AU.mic='error'; AU.err='Микрофон недоступен: '+(e&&e.message||e); return false }
}
/* Только для проверок: ?fakemic=имя — вместо микрофона играет запись из папки проверок слушателя (PLUSONE_TEST_DIR). */
const FAKEMIC=new URLSearchParams(location.search).get('fakemic');
async function fakeMic(){                       /* звук идёт только в поток, не в динамик: иначе он попал бы в захват вкладок */
  const c=new AudioContext(), buf=await c.decodeAudioData(await (await fetch('/test/'+encodeURIComponent(FAKEMIC))).arrayBuffer());
  const src=c.createBufferSource(), dst=c.createMediaStreamDestination(); src.buffer=buf; src.connect(dst); src.start(); window.fakeMicAt=Date.now();
  return dst.stream;
}
/* Микрофон отдаёт одни нули (Bluetooth-гарнитура переключает режим): через 4 с переоткрываем сами. */
function micWatch(zero,n){
  if(!zero){AU.zero=0; if(AU.mic==='zeros') AU.mic='on'; return}
  AU.zero+=n;
  if(AU.zero>=64000&&!AU.retry){AU.retry=1; AU.zero=0; openMic()}
  else if(AU.retry&&AU.zero>=128000) AU.mic='zeros';
}
/* Выбор вкладки. Подсказки окну выбора: сразу раздел вкладок Chrome, своя вкладка не предлагается, звук вкладки включён,
   кнопка «Показать эту вкладку» в полосе Chrome переключает вкладку без остановки записи. */
async function pickTab(){
  const opts={video:{displaySurface:'browser'},audio:TAB_AUDIO,preferCurrentTab:false,selfBrowserSurface:'exclude',surfaceSwitching:'include',systemAudio:'include'};
  let ctl=null; if(window.CaptureController){ctl=new CaptureController(); opts.controller=ctl}
  let s;
  const gen=AU.gen;
  try{ s=await navigator.mediaDevices.getDisplayMedia(opts) }
  catch(e){ if(AU.tab!=='on') AU.tab=(e&&e.name==='NotAllowedError')?'none':'error'; render(); return false }
  try{ if(ctl&&ctl.setFocusBehavior) ctl.setFocusBehavior('no-focus-change') }catch(e){}
  if(gen!==AU.gen&&D&&D.status!=='live'){ s.getTracks().forEach(t=>t.stop()); return false }
  const a=s.getAudioTracks()[0], v=s.getVideoTracks()[0];
  if(!a){ s.getTracks().forEach(t=>t.stop()); if(AU.tab!=='on') AU.tab='noaudio'; render(); return false }
  await ensureCtx();
  const label=(v&&v.label)||a.label||''; AU.surface=(v&&v.getSettings&&v.getSettings().displaySurface)||'';
  if(v) v.stop();                                                      /* картинка не нужна: звук вкладки продолжает идти */
  const old=AU.them; AU.them=hook(new MediaStream([a]),'them'); if(old) old.close();
  AU.tab='on'; AU.tabLabel=label.replace(/^web-contents-media-stream:\/\/.*$/,''); AU.tabSince=Date.now(); AU.speech.them=0;
  a.onended=()=>{ if(AU.them&&AU.them.stream.getAudioTracks()[0]===a){AU.tab='ended'; AU.level.them=0; render(); report()} };
  render(); report(); return true;
}
function closeAudio(){
  AU.gen++; AU.send=false; [AU.me,AU.them].forEach(h=>h&&h.close()); AU.me=AU.them=null;
  if(AU.ctx){try{AU.ctx.close()}catch(e){}} AU.ctx=null; AU.on=false; AU.mic='off'; AU.tab='none'; AU.level={me:0,them:0};
}

/* ---------- встреча ---------- */
async function api(path,body){
  const r=await fetch(path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  return r.json();
}
async function start(){
  $('go').disabled=true; AU.err='';
  if(!AU.room) await pickTab();                                         /* окно выбора — первым, пока жест пользователя свежий */
  const ok=await openMic();
  $('go').disabled=false;
  if(!ok && AU.tab!=='on'){ render(); return }
  AU.on=true; AU.send=true;
  await api('/api/control',{action:'start',mode:AU.room?'room':'call'}); poll(); report();
}
async function stop(){ closeAudio(); await api('/api/control',{action:'stop'}); poll(); report() }
async function resume(){                                                /* после перезагрузки страницы посреди встречи */
  AU.err=''; await ensureCtx();
  await openMic();                                                      /* заново и внутри нажатия: так браузер точно даёт звук */
  if(!AU.room && AU.tab!=='on') await pickTab();
  AU.on=true; AU.send=true; render(); report();
}

/* ---------- состояние каналов и предупреждение ---------- */
function problem(){
  if(!D||D.status!=='live') return null;
  if(D.played&&!AU.on) return null;                                   /* встречу проигрывает meet play: звука нет */
  if(!AU.on) return {t:'Запись прервалась', s:'Страницу перезагрузили. Звук не пишется, пока не продолжишь.', b:'Продолжить запись', f:resume};
  if(AU.suspended) return {t:'Браузер приостановил звук', s:'Нажми, чтобы запись пошла.', b:'Продолжить запись', f:resume};
  if(AU.mic==='error') return {t:'Микрофон недоступен', s:AU.err, b:'Попробовать снова', f:openMic};
  if(AU.mic==='zeros') return {t:'Микрофон молчит', s:'Проверь, что выбран нужный микрофон и он не выключен.', b:'Переоткрыть микрофон', f:()=>{AU.retry=0; openMic()}};
  if(AU.room) return null;
  if(AU.tab==='noaudio') return {t:'Собеседника не слышу: вкладка выбрана без звука', s:'В окне выбора включи «Поделиться звуком вкладки».', b:'Выбрать вкладку', f:pickTab};
  if(AU.tab==='ended') return {t:'Собеседника не слышу: показ вкладки остановлен', s:'Запись микрофона идёт. Выбери вкладку созвона снова.', b:'Выбрать вкладку', f:pickTab};
  if(AU.tab!=='on') return {t:'Собеседника не слышу — выбери вкладку созвона', s:'Запись микрофона идёт. Звук другой стороны берётся из вкладки Chrome с созвоном.', b:'Выбрать вкладку', f:pickTab};
  const now=Date.now(), quiet=(now-Math.max(AU.speech.them,AU.tabSince))/1000;
  if(quiet>SILENT_SEC && now-AU.speech.me<60000) return {t:'По вкладке тишина '+Math.round(quiet)+' с', s:'Та ли вкладка выбрана? Не выключен ли звук созвона?', b:'Выбрать другую вкладку', f:pickTab, soft:true};
  return null;
}
function warnText(){ const p=problem(); return p?p.t:'' }
function report(){
  const tab=AU.room?'room':(AU.tab==='on'&&problem()&&problem().soft?'silent':AU.tab);
  api('/api/client',{mic:AU.on?AU.mic:'off',tab,tab_label:AU.tabLabel,mic_label:AU.micLabel,warn:warnText()}).catch(()=>{});
}

/* ---------- отрисовка ---------- */
function bar(id,v,on){ const el=$(id); el.classList.toggle('off',!on); el.querySelector('.meter i').style.width=(on?Math.min(100,Math.round(Math.sqrt(v||0)*260)):0)+'%' }
function render(){
  if(!D) return;
  const live=D.status==='live';
  $('title').textContent=D.title||'';
  const g=$('go'); g.textContent=live?'Закончить':(D.status==='done'?'Продолжить':'Начать встречу'); g.classList.toggle('stop',live);
  bar('ch-me',AU.level.me,AU.on&&AU.mic==='on'); bar('ch-them',AU.level.them,AU.on&&AU.tab==='on');
  $('info-me').textContent=AU.on?(AU.mic==='on'?(AU.micLabel||'микрофон'):AU.mic==='zeros'?'микрофон молчит':'микрофон недоступен'):'микрофон';
  $('ch-me').classList.toggle('bad',AU.on&&AU.mic!=='on');
  document.querySelector('.audio').hidden=!!D.played&&!AU.on;
  $('ch-them').hidden=AU.room;
  const tabInfo={on:AU.tabLabel||'вкладка выбрана',noaudio:'вкладка без звука',ended:'показ остановлен',error:'не удалось выбрать вкладку',none:'вкладка не выбрана'}[AU.tab]||'';
  $('info-them').textContent=tabInfo; $('ch-them').classList.toggle('bad',live&&AU.tab!=='on');
  const p=problem(); $('alert').hidden=!p;
  $('pick').textContent=AU.tab==='on'?'Другая вкладка':'Выбрать вкладку'; $('pick').hidden=!live||!!p;     /* при предупреждении кнопка одна — в нём */
  if(p){ $('alert-text').innerHTML=esc(p.t)+'<small>'+esc(p.s)+'</small>'; $('alert-btn').textContent=p.b; $('alert-btn').onclick=p.f }
  const on=D.waiting||(D.obs_age!=null&&D.obs_age<100);
  $('agent-dot').classList.toggle('on',on); $('agent-text').textContent=on?'агент слушает':'агент не на связи';
  $('asr').textContent=D.asr&&D.asr.ready?'':(D.asr&&D.asr.error?'распознавание: '+D.asr.error:'распознавание греется…');
}
/* итог встречи (meet final): заголовки и пункты markdown — простым текстом */
let finalShown=null;
function renderFinal(){
  const el=$('final');
  if(!D.final){ el.hidden=true; finalShown=null; return }
  if(finalShown===D.rev) return; finalShown=D.rev;
  fetch('/api/final').then(r=>r.json()).then(j=>{
    const md=(j.md||'').trim(); if(!md){ el.hidden=true; return }
    el.innerHTML=md.split('\n').map(l=>{
      const t=l.trim(); if(!t) return '';
      if(t.startsWith('## ')) return '<h3>'+esc(t.slice(3))+'</h3>';
      if(t.startsWith('# ')) return '<h2>'+esc(t.slice(2))+'</h2>';
      if(/^[-*] /.test(t)) return '<p class="li">'+esc(t.slice(2))+'</p>';
      return '<p>'+esc(t)+'</p>';
    }).join('');
    el.hidden=false;
  }).catch(()=>{});
}
function renderFull(){
  const f=$('feed');
  renderFinal();
  /* пробел: «ищу», пока агент ищет (как у вопроса); после ответа — ответ; промолчал или «не нашёл» — карточки нет */
  /* плановый просмотр: карточка только если агент ответил; пока читает и если промолчал — ничего */
  f.innerHTML=(D.feed||[]).filter(e=>e.kind==='review'?(e.state==='answered'&&e.answer&&!e.miss):(e.kind!=='gap'||e.state==='taken'||(e.state==='answered'&&e.answer&&!e.miss))).map(e=>{
    const wait=e.state==='new'||e.state==='taken';
    const q=e.kind==='note'||e.kind==='review'?'':e.kind==='ask'?esc(e.q):(e.spk?esc(e.spk)+': ':'')+'«'+esc(e.q)+'»';
    const a=wait?'ищу':e.state==='skipped'?'без ответа':esc(e.answer);
    const meta=[e.miss?'не нашёл':'',e.src||'',e.sec!=null&&!wait&&e.kind!=='note'&&e.kind!=='review'?Math.round(e.sec)+' с':''].filter(Boolean).map(esc).join(' · ');
    return '<div class="item'+(wait?' wait':e.miss||e.state==='skipped'?' miss':' done')+'">'+(q?'<div class="q">'+q+'</div>':'')+'<div class="a">'+a+'</div>'+(meta?'<div class="src">'+meta+'</div>':'')+'</div>';
  }).reverse().join('');
  const L=$('lines'), stick=L.scrollTop+L.clientHeight>=L.scrollHeight-30;
  /* подпись говорящего: время серым, имя или «Участник N» — своим цветом по порядку появления голоса; «Я» — серым */
  L.innerHTML=(D.lines||[]).map(l=>'<p class="'+esc(l.src)+'"><span class="w">'+esc(l.c.replace(/^00:/,''))+
    (l.who?' <b class="'+(l.me?'':l.v==null?(l.src==='them'?'v1':''):'v'+(l.v%6))+'">'+esc(l.who)+'</b>':'')+'</span>'+esc(l.x)+'</p>').join('');
  if(stick) L.scrollTop=L.scrollHeight;
  const nv=D.voices||0;
  $('nlines').textContent=(D.nlines?String(D.nlines):'')+(nv?' · '+nv+' '+plural(nv,'голос','голоса','голосов'):'');
}
function plural(n,a,b,c){const m=n%10,h=n%100; return m===1&&h!==11?a:m>=2&&m<=4&&(h<12||h>14)?b:c}
function tick(){
  if(!D) return;
  const s=Math.round(D.elapsed||0); $('clock').textContent=(s>=3600?Math.floor(s/3600)+':':'')+String(Math.floor(s%3600/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0');
  render();
}
function poll(){
  if(busy) return; busy=true;
  fetch('/api/state?rev='+(D?D.rev:-1)).then(r=>r.json()).then(j=>{
    if(j.full){ const first=!D; D=j; renderFull(); if(first) boot2() }
    else if(D) Object.assign(D,j);
    tick();
  }).catch(()=>{}).then(()=>{busy=false});
}
async function boot2(){
  AU.room=D.mode==='room'; $('room').checked=AU.room;
  if(D.status==='live'&&!D.played){           /* перезагрузка посреди встречи: микрофон — сам, если браузер позволит; вкладка — по кнопке */
    if(await openMic()){ AU.on=true; AU.send=true; if(AU.suspended) AU.on=true }
    render(); report();
  }
}

$('go').addEventListener('click',()=>{ if(!D) return; D.status==='live'?stop():start() });
$('pick').addEventListener('click',pickTab);
$('room').addEventListener('change',e=>{ AU.room=e.target.checked; if(D&&D.status==='live') api('/api/control',{action:'mode',mode:AU.room?'room':'call'}); render(); report() });
$('q').addEventListener('input',()=>{ $('send').disabled=!$('q').value.trim() });
$('ask').addEventListener('submit',async ev=>{
  ev.preventDefault(); const q=$('q').value.trim(); if(!q) return;
  $('send').disabled=true; try{ await api('/api/ask',{q}); $('q').value='' }catch(e){} poll();
});
window.addEventListener('beforeunload',ev=>{ if(D&&D.status==='live'&&AU.on){ev.preventDefault(); ev.returnValue=''} });
setInterval(poll,600); setInterval(tick,1000); setInterval(()=>{ if(D&&D.status==='live') report() },3000);
window.PLUSONE={AU,pickTab,openMic,start,stop,problem};       /* для проверок из скрытого браузера */
poll();
})();

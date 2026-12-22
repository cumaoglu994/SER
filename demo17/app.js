'use strict'
const $=id=>document.getElementById(id)
const icons={
 mic:'M9 5a3 3 0 0 1 6 0v7a3 3 0 0 1-6 0z M5 10v2a7 7 0 0 0 14 0v-2 M12 19v3 M8 22h8',
 file:'M14 2H5v20h14V7z M14 2v6h5 M9 13v2m3-4v6m3-5v4',
 expand:'M3 9V3h6 M15 3h6v6 M21 15v6h-6 M9 21H3v-6',
 info:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M12 11v6 M12 7v.2',
 shield:'M12 2l8 3v6q0 7-8 11-8-4-8-11V5z M8 12l3 3 5-6',
 reset:'M3 4v6h6 M4 9a9 9 0 1 1 1 9',upload:'M12 16V3 M6 9l6-6 6 6 M3 15v6h18v-6',
 stop:'M5 5h14v14H5z',play:'M7 4l12 8-12 8z',x:'M5 5l14 14M19 5L5 19',
 wave:'M2 11v3m5-7v11m5-15v18m5-13v9m5-7v4',
 Mutlu:'M6 9v1m12-1v1M5 14q7 10 14 0',Üzgün:'M6 9v1m12-1v1M6 18q6-7 12 0',
 Sakin:'M3 9q3 3 6 0m6 0q3 3 6 0M9 16h6',Kızgın:'M3 6l6 3m6 0l6-3M6 11v1m12-1v1M8 18q4-4 8 0'
}
const svg=k=>'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+icons[k]+'"/></svg>'
document.querySelectorAll('[data-icon]').forEach(el=>el.insertAdjacentHTML('afterbegin',svg(el.dataset.icon)))
const names=['Mutlu','Üzgün','Sakin','Kızgın'],tones=['#df8a0a','#5473dd','#109c81','#d95060'],tints=['#fff6e4','#edf2ff','#e7f8f2','#ffedef']
const tone=(el,i)=>{el.style.setProperty('--tone',tones[i]);el.style.setProperty('--tint',tints[i])}
const secs=s=>[Math.floor(s/60),Math.floor(s%60)].map(x=>String(x).padStart(2,'0')).join(':')
const num=x=>x.toFixed(3).replace('.',',')
let finishMic=null
let mode='mic',ready=false,busy=false,epoch=0,stream,ctx,node,player,clock,abort,meta,preview
names.forEach((n,i)=>{
  const row=document.createElement('div'); row.className='score';tone(row,i)
  row.innerHTML='<strong>'+n+'</strong><div class="track"><i></i><b hidden></b></div><span class="value">—</span>'
  $('bars').append(row)
})
function message(txt=''){$('notice').textContent=txt;$('notice').hidden=!txt}
function bars(scores){
  const lo=Math.min(0,...(scores||[])),hi=Math.max(.001,...(scores||[])),zero=-lo/(hi-lo)*100
  Array.from($('bars').children).forEach((el,i)=>{
    const v=scores?.[i]||0
    el.querySelector('.value').textContent=scores?num(v):'—'
    const line=el.querySelector('i'),mark=el.querySelector('b')
    line.style.left=zero+Math.min(0,v)*100/(hi-lo)+'%'
    line.style.width=Math.abs(v)*100/(hi-lo)+'%'
    mark.hidden=lo===0;mark.style.left=zero+'%'
    el.classList.toggle('top',!!scores&&v===Math.max(...scores))
  })
}
function clearResult(){
  $('timing').textContent='Beklemede';$('result').textContent='Ses bekleniyor'
  $('source').textContent='Henüz bir kayıt analiz edilmedi.';$('hero').removeAttribute('style')
  $('orb').innerHTML=svg('wave');bars(null)
}
function show(result,source){
  const i=result.winner
  tone($('hero'),i);$('orb').innerHTML=svg(names[i])
  $('result').textContent=names[i];$('source').textContent=source
  $('timing').textContent=result.ms+' ms';bars(result.scores)
  const item=document.createElement('div');item.className='item'
  for(const [tag,str] of [['time',new Date().toLocaleTimeString('tr-TR')],['span',source],['strong',names[i]],['small',result.ms+' ms']]){
    const el=document.createElement(tag);el.textContent=str;item.append(el)
  }
  $('list').prepend(item);$('history').hidden=false
  if($('list').children.length>8)$('list').lastChild.remove()
}
function draw(samples){
  preview=samples
  const canvas=$('wave'),w=canvas.clientWidth,h=canvas.clientHeight,scale=devicePixelRatio
  if(!w||!h)return
  canvas.width=w*scale;canvas.height=h*scale
  const c=canvas.getContext('2d');c.scale(scale,scale)
  const g=c.createLinearGradient(0,0,w,0)
  g.addColorStop(0,'#c0b5fe');g.addColorStop(.4,'#7853ee');g.addColorStop(.7,'#6140dc');g.addColorStop(1,'#b3a9f6')
  c.strokeStyle=g;c.lineCap='round';c.lineWidth=3
  const n=Math.floor(w/6)
  for(let i=0;i<n;i++){
    const t=i/n
    let v=0
    if(samples){
      for(let j=Math.floor(t*samples.length);j<(i+1)*samples.length/n;j++)v=Math.max(v,Math.abs(samples[j]||0))
      v=Math.min(.96,Math.sqrt(v)*1.8)
    }else{
      v=(.05+.73*Math.exp(-((t-.38)**2)*83)+.48*Math.exp(-((t-.65)**2)*120))*(.25+.73*Math.abs(Math.sin(41*i+.4)))
    }
    const amp=Math.max(.5,v*h*.47)
    c.beginPath();c.moveTo(3+i*6,h/2-amp);c.lineTo(3+i*6,h/2+amp);c.stroke()
  }
}
new ResizeObserver(()=>draw(preview)).observe($('wave'))
function button(){
  $('action').disabled=!ready
  $('action').innerHTML=busy?svg('stop')+'Durdur':mode==='mic'?svg('mic')+'Mikrofonu başlat':svg('upload')+'Dosya seç'
  document.body.classList.toggle('live',busy)
}
function endCapture(){
  finishMic=null
  if(node){node.port.onmessage=null;node.disconnect();node=null}
  stream?.getTracks().forEach(t=>t.stop());stream=null
  if(ctx){ctx.close().catch(()=>{});ctx=null}
  clearInterval(clock)
}
function cancel(){
  epoch++;abort?.abort();abort=null
  endCapture()
  if(player){player.pause();player=null}
  document.querySelectorAll('.playing').forEach(el=>el.classList.remove('playing'))
  busy=false;button()
}
function idle(){
  const file=mode==='file'
  $('drop').hidden=!file;$('wave').hidden=file;$('hint').hidden=file
  $('state').parentElement.hidden=file
  $('state').textContent='Mikrofon kapalı';$('timer').textContent='00:00'
  $('hint').textContent='Başlatın ve kısa bir ifade söyleyin.'
  draw(null);button()
}
function switchMode(m){
  cancel();mode=m;message();clearResult()
  for(const k of ['file','mic'])$(k).setAttribute('aria-pressed',String(k===mode))
  idle()
}
function start(state){
  cancel();busy=true;button();message();clearResult()
  abort=new AbortController()
  $('wave').hidden=false;$('drop').hidden=true;$('hint').hidden=false;$('state').parentElement.hidden=false
  $('state').textContent=state;$('timer').textContent='00:00';$('hint').textContent='Hazırlanıyor…';draw(null)
  return epoch
}
function fail(e,id){
  if(id!==epoch)return
  cancel();idle();message(e.name==='NotAllowedError'?'Mikrofon izni verilmedi. Tarayıcı ve sistem izinlerini kontrol edin.':e.name==='NotFoundError'?'Kullanılabilir mikrofon bulunamadı.':e.message||'İşlem tamamlanamadı.')
}
async function request(samples,rate,key){
  const response=await fetch(key?'/demo/'+key:'/analyze',{method:'POST',headers:{'Content-Type':'application/octet-stream','X-Rate':String(rate)},body:samples,signal:abort.signal})
  const data=await response.json().catch(()=>{throw new Error('Sunucu yanıt vermedi. Lütfen tekrar deneyin.')})
  if(!response.ok)throw new Error(data.error||'Model yanıt vermedi.')
  return data
}
async function microphone(){
  const id=start('İzin bekleniyor')
  try{
    if(!navigator.mediaDevices?.getUserMedia||!window.AudioWorkletNode)throw new Error('Güncel Chrome veya Safari ile güvenli bir bağlantı üzerinden açın.')
    ctx=new AudioContext({sampleRate:48000});await ctx.resume()
    if(id!==epoch)return
    const input=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,noiseSuppression:true,autoGainControl:false}})
    if(id!==epoch){input.getTracks().forEach(t=>t.stop());return}
    stream=input
    stream.getAudioTracks()[0].onended=()=>fail(new Error('Mikrofon bağlantısı kesildi.'),id)
    await ctx.audioWorklet.addModule('/capture.js')
    if(id!==epoch)return
    const sr=ctx.sampleRate,src=ctx.createMediaStreamSource(stream),mute=ctx.createGain()
    mute.gain.value=0;node=new AudioWorkletNode(ctx,'capture')
    src.connect(node);node.connect(mute);mute.connect(ctx.destination)
    const begin=Date.now()
    clock=setInterval(()=>$('timer').textContent=secs((Date.now()-begin)/1000),200)
    $('state').textContent='Dinleniyor';$('hint').textContent='Kısa konuşun ve ardından duraklayın.'
    let chunks=[],before=[],quiet=0,voiced=0,floor=.001,inFlight=false,waiting=null,seq=0
    const recent=new Float32Array(sr*.75)
    let stopping=false
    function flush(){
      if(voiced>=4){
        const frame=new Float32Array(chunks.length*chunks[0].length)
        chunks.forEach((v,i)=>frame.set(v,i*v.length))
        send(frame)
      }
      chunks=[];voiced=0;quiet=0
    }
    finishMic=()=>{
      endCapture();stopping=true;waiting=null
      flush()
      if(!inFlight){cancel();idle()}
      else{$('state').textContent='Mikrofon kapalı';$('hint').textContent='Son parça çözümleniyor…'}
    }
    async function send(frame){
      if(inFlight){waiting=frame;return}
      inFlight=true;$('hint').textContent='Konuşma çözümleniyor…'
      try{
        const r=await request(frame,sr)
        if(id!==epoch)return
        show(r,'Mikrofon · '+(++seq)+'. parça');message()
        $('hint').textContent='Dinleniyor · Yeni bir ifade söyleyin.'
      }catch(e){if(id===epoch){message(e.message);$('hint').textContent='Dinleniyor'}}
      finally{inFlight=false;if(id===epoch&&waiting){const next=waiting;waiting=null;send(next)}else if(id===epoch&&stopping){cancel();idle()}}
    }
    node.port.onmessage=({data:chunk})=>{
      if(id!==epoch)return
      recent.copyWithin(0,chunk.length);recent.set(chunk,recent.length-chunk.length);draw(recent)
      let sum=0;for(const v of chunk)sum+=v*v
      const rms=Math.sqrt(sum/chunk.length)
      const loud=rms>Math.max(.004,Math.min(.025,floor*3))
      if(!chunks.length&&!loud){
        floor=.96*floor+.04*rms;before.push(chunk);if(before.length>4)before.shift();return
      }
      if(!chunks.length){chunks=before;before=[]}
      chunks.push(chunk)
      if(loud){voiced++;quiet=0}else quiet++
      if(quiet>=9||chunks.length>=75)flush()
    }
  }catch(e){fail(e,id)}
}
async function fileInput(file){
  if(!file||!ready)return
  const id=start(file.name)
  try{
    if(file.size>25*1024*1024)throw new Error('25 MB veya daha küçük bir dosya seçin.')
    const data=await file.arrayBuffer()
    if(id!==epoch)return
    const decoder=new OfflineAudioContext(1,1,44100)
    const audio=await decoder.decodeAudioData(data).catch(()=>{throw new Error('Dosya açılamadı. WAV veya MP3 olarak deneyin.')})
    if(id!==epoch)return
    if(audio.duration>60||audio.duration<.2)throw new Error('0,2 ile 60 saniye arasında bir ses dosyası seçin.')
    const x=new Float32Array(audio.length)
    for(let c=0;c<audio.numberOfChannels;c++){
      const ch=audio.getChannelData(c)
      for(let j=0;j<x.length;j++)x[j]+=ch[j]/audio.numberOfChannels
    }
    draw(x);$('timer').textContent=secs(audio.duration)
    const scores=[0,0,0,0],n=Math.ceil(audio.duration/3)
    let total=0,ms=0,used=0
    for(let j=0;j<n;j++){
      if(id!==epoch)return
      const frame=x.slice(Math.floor(x.length*j/n),Math.floor(x.length*(j+1)/n))
      $('hint').textContent='Analiz ediliyor · '+(j+1)+' / '+n
      let r
      try{r=await request(frame,audio.sampleRate)}catch(e){if(id!==epoch)return;if(e.message.startsWith('Ses yetersiz'))continue;throw e}
      if(id!==epoch)return
      r.scores.forEach((v,k)=>scores[k]+=v*frame.length)
      total+=frame.length;ms+=r.ms;used++
    }
    if(id!==epoch)return
    if(!total)throw new Error('Yeterli ses bulunamadı. Daha belirgin bir kayıt seçin.')
    show({scores:scores.map(v=>v/total),winner:scores.indexOf(Math.max(...scores)),ms},'Dosya · '+used+' parça')
    $('hint').textContent=used+' / '+n+' parça analiz edildi'
    busy=false;button()
  }catch(e){fail(e,id)}
}
async function sample(key,el,i){
  const title=meta.words[$('word').value]+' · '+names[i]
  const id=start(title)
  el.classList.add('playing')
  try{
    $('hint').textContent='TurEV-DB · Örnek oynatılıyor'
    const a=player=new Audio('/sample/'+key)
    const playback=new Promise((resolve,reject)=>{a.onended=resolve;a.play().catch(reject)})
    const wave=fetch('/sample/'+key,{signal:abort.signal}).then(res=>res.arrayBuffer())
      .then(buf=>new OfflineAudioContext(1,1,44100).decodeAudioData(buf))
      .then(data=>{if(id===epoch)draw(data.getChannelData(0))})
    const [r]=await Promise.all([request(new Uint8Array(0),0,key),playback,wave])
    if(id!==epoch)return
    $('timer').textContent=secs(a.duration)
    $('hint').textContent='Gerçek etiket · '+names[i]+'  /  Konuşmacı 1984'
    show(r,'LOSO örneği · '+title)
    el.classList.remove('playing');busy=false;button()
  }catch(e){fail(e,id)}
}
function renderSamples(){
  $('clips').replaceChildren()
  names.forEach((n,i)=>{
    const key=$('word').value+'-'+i
    if(!meta.samples.includes(key))return
    const b=document.createElement('button');b.innerHTML=svg('play')+n;tone(b,i)
    b.onclick=()=>sample(key,b,i);$('clips').append(b)
  })
}
$('action').onclick=()=>{
  if(finishMic){finishMic();return}
  if(busy){cancel();idle();return}
  if(mode==='mic')microphone()
  else $('picker').click()
}
$('picker').onchange=e=>{fileInput(e.target.files[0]);e.target.value=''}
$('drop').onclick=()=>$('picker').click()
$('display').ondragover=e=>{e.preventDefault();$('display').classList.add('drag')}
$('display').ondragleave=()=>$('display').classList.remove('drag')
$('display').ondrop=e=>{e.preventDefault();$('display').classList.remove('drag');switchMode('file');fileInput(e.dataTransfer.files[0])}
for(const k of ['mic','file'])$(k).onclick=()=>switchMode(k)
$('reset').onclick=()=>{switchMode(mode);$('clear').click()}
$('clear').onclick=()=>{$('list').replaceChildren();$('history').hidden=true}
$('word').onchange=()=>{switchMode(mode);renderSamples()}
$('about').onclick=()=>$('details').showModal()
$('close').onclick=()=>$('details').close()
$('expand').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}catch{message('Tarayıcının tam ekran kısayolunu kullanın.')}}
window.addEventListener('pagehide',()=>{cancel();idle()})
document.addEventListener('visibilitychange',()=>{if(document.hidden&&busy){cancel();idle()}})
switchMode('mic')
fetch('/status').then(r=>{if(!r.ok)throw new Error();return r.json()}).then(data=>{
  if(!Array.isArray(data.samples))throw new Error()
  meta=data;ready=true;$('health').className='ok';$('health').textContent='Model hazır';button()
  if(data.samples.length){
    Object.entries(meta.words).forEach(([key,label])=>{if(meta.samples.some(v=>v.startsWith(key+'-')))$('word').add(new Option(label,key))})
    renderSamples();$('samples').hidden=false
  }
}).catch(()=>{$('health').textContent='Bağlantı yok';message('Model bağlantısı kurulamadı. Biraz sonra sayfayı yenileyin.')})

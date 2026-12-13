import {useEffect, useRef, useState} from 'react'
import {createRoot} from 'react-dom/client'
import './style.css'
import {Account, History, SaveAttempt, cloudEnabled, useSession} from './cloud'
import {nextHold} from './recommendation'

type Point = [number, number]
// Hold polygons live in wall-reference pixels. Result joints live in current-frame pixels.
type Hold = {first_seen?:number; id:number; colour:string; polygon:Point[]}
type Wall = {wall_id:string; width:number; height:number; holds:Hold[]}
type WallPhoto = {name:string;body:Blob}
type PhotoSearch = {wall:Wall;matches:(number|null)[]}
type Route = {wall_id:string; hold_ids:number[]; start_ids:number[]; finish_ids:number[]; manual:Hold[]}
type Detection = {recovered:boolean; candidate:string|null; confirmed:string|null; checked:number; matches:number; ambiguous:boolean}
type Usage = {id:number; placements:number; seconds:number; limbs:Record<string,number>}
type Climb = {status:string; started:number|null; completed:number|null; duration:number|null; holds:Usage[]; off:number[]; placements:number; unverified_samples?:number}
type Result = {visibility?:Record<number,string>; possible_contacts?:Record<string,{hold:number; reason:string}>; added?:Hold[]; projection:number[]|null; secondary?:{ids:number[];projection:number[]}|null; climb:Climb; detection:Detection|null; seconds:number; joints:Record<number,Point>; contacts:Record<string,[string,number|null]>; milliseconds:number; used:number; off:number[]; endpoints:{start:number|null;finish:number|null}}
function project([x,y]:Point, m?:number[]|null){
  if(!m)return [x,y]
  const z=m[6]*x+m[7]*y+m[8]
  return [(m[0]*x+m[1]*y+m[2])/z,(m[3]*x+m[4]*y+m[5])/z]
}
const bones = [[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]]
const pigments: Record<string,string> = {red:'#ff5757',orange:'#ffa046',yellow:'#f3df63',green:'#98d56e',cyan:'#66e4e6',blue:'#7b9bff',purple:'#bd8bff',pink:'#ff8bcf',black:'#222',grey:'#aaa',white:'#fafafa'}
type Timing = {frame:number; seconds:number; encode_ms:number; round_trip_ms:number; server_ms:number}
const disclaimer = 'CruxVision estimates contact from visible video evidence. People, volumes and wall geometry can obscure holds. Extra photos help identify the route, but cannot confirm contact that stays hidden throughout the recording.'
const percentile = (values:number[], q:number) => {
  if(!values.length) return 0
  const sorted=[...values].sort((a,b)=>a-b)
  return sorted[Math.min(sorted.length-1,Math.floor(q*sorted.length))]
}
const blank = (wall:Wall):Route => ({wall_id:wall.wall_id, hold_ids:wall.holds.map(h=>h.id),start_ids:[],finish_ids:[],manual:[]})

const clipSampleInterval = 0.1
const maxOverlayAge = 0.55

function sampleIndex(frames:Result[],time:number){
  let low=0, high=frames.length
  while(low<high){
    const mid=Math.floor((low+high)/2)
    if(frames[mid].seconds<=time)low=mid+1
    else high=mid
  }
  return low-1
}

function clock(seconds:number){
  const whole=Math.floor(Number.isFinite(seconds)?seconds:0)
  return [Math.floor(whole/60),whole%60].map(n=>String(n).padStart(2,'0')).join(':')
}

// Animate only the skeleton between observations. Contact decisions stay on measured samples.
function Skeleton({sample,player,frames}:{sample:Result;player:HTMLVideoElement|null;frames:Result[]}){
  const [time,setTime]=useState(sample.seconds)
  useEffect(()=>{
    if(!player)return
    let id=0
    const update=()=>{
      setTime(player.currentTime)
      if(!player.paused)id=requestAnimationFrame(update)
    }
    const start=()=>{cancelAnimationFrame(id);update()}
    player.addEventListener('play',start)
    player.addEventListener('seeked',start)
    start()
    return ()=>{
      cancelAnimationFrame(id)
      player.removeEventListener('play',start)
      player.removeEventListener('seeked',start)
    }
  },[player])
  const index=sampleIndex(frames,time)
  const before=frames[index], after=frames[index+1]
  function point(joint:number):Point|undefined{
    const observed=sample.joints[joint]
    const a=before?.joints[joint], b=after?.joints[joint]
    if(!observed||!a||!b||after.seconds-before.seconds>maxOverlayAge||Math.hypot(b[0]-a[0],b[1]-a[1])>120)return observed
    const fraction=(time-before.seconds)/(after.seconds-before.seconds)
    return [a[0]+(b[0]-a[0])*fraction,a[1]+(b[1]-a[1])*fraction]
  }
  return <g stroke="#6be7ff" strokeWidth="3">{bones.map(([a,b])=>{
    const from=point(a),to=point(b)
    return from&&to&&<line key={a+'-'+b} x1={from[0]} y1={from[1]} x2={to[0]} y2={to[1]} vectorEffect="non-scaling-stroke"/>
  })}</g>
}

function jpeg(source:HTMLVideoElement|HTMLImageElement, canvas=document.createElement('canvas'), quality=.9):Promise<Blob> {
  const width = source instanceof HTMLVideoElement ? source.videoWidth : source.naturalWidth
  const height = source instanceof HTMLVideoElement ? source.videoHeight : source.naturalHeight
  const ratio = Math.min(1,1600/Math.max(width,height))
  if (!width || !height) return Promise.reject(Error('Wait for the media to load.'))
  const scaledWidth = Math.round(width*ratio)
  const scaledHeight = Math.round(height*ratio)
  if (canvas.width !== scaledWidth || canvas.height !== scaledHeight) {
    canvas.width = scaledWidth
    canvas.height = scaledHeight
  }
  canvas.getContext('2d')!.drawImage(source,0,0,canvas.width,canvas.height)
  return new Promise((resolve,reject)=>canvas.toBlob(blob=>blob ? resolve(blob) : reject(Error('Could not capture frame.')),'image/jpeg',quality))
}

async function referencePhoto(file:File,width:number,height:number):Promise<Blob>{
  const image=new Image()
  const url=URL.createObjectURL(file)
  try{
    image.src=url
    await image.decode()
    const canvas=document.createElement('canvas')
    canvas.width=width;canvas.height=height
    const scale=Math.min(width/image.naturalWidth,height/image.naturalHeight)
    const w=image.naturalWidth*scale,h=image.naturalHeight*scale
    canvas.getContext('2d')!.drawImage(image,(width-w)/2,(height-h)/2,w,h)
    return await new Promise<Blob>((resolve,reject)=>canvas.toBlob(blob=>blob?resolve(blob):reject(Error('Could not read the wall photo.')),'image/jpeg',.92))
  }finally{URL.revokeObjectURL(url)}
}

function waitForVideo(media:HTMLVideoElement, event:'loadeddata'|'seeked', action:()=>void):Promise<void> {
  return new Promise((resolve,reject)=>{
    const cleanup=()=>{
      clearTimeout(timer)
      media.removeEventListener(event,done)
      media.removeEventListener('error',failed)
    }
    const done=()=>{cleanup();resolve()}
    const failed=()=>{cleanup();reject(Error(event==='seeked'?'Could not seek in this video.':'Could not load the video for analysis.'))}
    const timer=setTimeout(failed,event==='seeked'?5000:15000)
    media.addEventListener(event,done,{once:true})
    media.addEventListener('error',failed,{once:true})
    action()
  })
}

async function searchWallPhotos(wallId:string,photos:WallPhoto[],frames:Blob[]):Promise<PhotoSearch>{
  const parts:BlobPart[]=[]
  for(const body of [...photos.map(photo=>photo.body),...frames]){
    const length=new ArrayBuffer(4)
    new DataView(length).setUint32(0,body.size,true)
    parts.push(length,body)
  }
  const response=await fetch('/api/wall/search?parent='+encodeURIComponent(wallId)+'&photos='+photos.length,
    {method:'POST',body:new Blob(parts)})
  const data=await response.json()
  if(!response.ok)throw Error(data.detail)
  return data
}

// A blurred opening frame gives too few repeatable wall features.
// Preserve a frame explicitly selected by scrubbing.
async function openingReference(video:HTMLVideoElement){
  if(video.currentTime>0 || !Number.isFinite(video.duration))return jpeg(video)
  const canvas=document.createElement('canvas')
  canvas.width=320
  canvas.height=Math.max(3,Math.round(320*video.videoHeight/video.videoWidth))
  const context=canvas.getContext('2d',{willReadFrequently:true})!
  let bestScore=-1
  let bestFrame:Blob|undefined
  for(const time of [0,.5,1,1.5,2]){
    if(time>=video.duration)break
    if(time>0)await waitForVideo(video,'seeked',()=>{video.currentTime=time})
    context.drawImage(video,0,0,canvas.width,canvas.height)
    const pixels=context.getImageData(0,0,canvas.width,canvas.height).data
    const stride=canvas.width*4
    let score=0
    for(let y=1;y<canvas.height-1;y++){
      for(let x=1;x<canvas.width-1;x++){
        const i=y*stride+x*4+1
        const edge=4*pixels[i]-pixels[i-4]-pixels[i+4]-pixels[i-stride]-pixels[i+stride]
        score+=Math.abs(edge)
      }
    }
    if(score>bestScore){
      bestFrame=await jpeg(video)
      bestScore=score
    }
  }
  return bestFrame??jpeg(video)
}

function receive(socket:WebSocket):Promise<Result & {ready?:boolean}> {
  return new Promise((resolve,reject)=>{
    const cleanup=()=>{clearTimeout(timer);socket.removeEventListener('message',message);socket.removeEventListener('close',closed)}
    const closed=()=>{cleanup();reject(Error('Tracking connection closed.'))}
    const message=(event:MessageEvent)=>{
      cleanup()
      const response=JSON.parse(event.data)
      if(response.error) reject(Error(response.error)); else resolve(response)
    }
    const timer=setTimeout(()=>{cleanup();reject(Error('Tracking response timed out.'))},30000)
    socket.addEventListener('message',message)
    socket.addEventListener('close',closed)
  })
}

function App(){
  const [kind,setKind]=useState<'photo'|'video'|'camera'>('photo')
  const [url,setUrl]=useState('')
  const [reference,setReference]=useState('')
  const [photos,setPhotos]=useState<File[]>([])
  const [photoStatus,setPhotoStatus]=useState('')
  const [unmatchedPhotos,setUnmatchedPhotos]=useState<WallPhoto[]>([])
  const [matchedPhotos,setMatchedPhotos]=useState<string[]>([])
  const [pickingFrame,setPickingFrame]=useState(false)
  const [wall,setWall]=useState<Wall>()
  const [route,setRoute]=useState<Route>()
  const [automatic,setAutomatic]=useState(true)
  const [colour,setColour]=useState('')
  const [mode,setMode]=useState('route')
  const [history,setHistory]=useState<Route[]>([])
  const [corner,setCorner]=useState<Point>()
  const [result,setResult]=useState<Result>()
  const [totals,setTotals]=useState<Result>()
  const [discovered,setDiscovered]=useState<Hold[]>([])
  const [fps,setFps]=useState(0)
  const [latency,setLatency]=useState<{median:number;p95:number}>()
  const [busy,setBusy]=useState('')
  const [error,setError]=useState('')
  const [name,setName]=useState('')
  const [ready,setReady]=useState(false)
  const [showLive,setShowLive]=useState(false)
  const session=useSession()
  const [attemptKey,setAttemptKey]=useState(0)
  const [savedCount,setSavedCount]=useState(0)
  const video=useRef<HTMLVideoElement>(null)
  const photo=useRef<HTMLImageElement>(null)
  const camera=useRef<MediaStream|null>(null)
  const connection=useRef<WebSocket|null>(null)
  const timeline=useRef<Result[]>([])
  // Client-side timings for the latest analysis, used for the latency benchmark.
  const timings=useRef<Timing[]>([])
  const generation=useRef(0)
  const mediaGeneration=useRef(0)
  const running=busy==='Tracking' || busy==='Analysing'
  const holds=wall ? [...wall.holds,...(route?.manual??[])] : []
  const visibleHolds=showLive&&result ? [...holds,...discovered.filter(h=>(h.first_seen??0)<=result.seconds)] : holds
  const active=new Set(Object.values(result?.contacts??{}).flatMap(([state,id])=>state==='contact'&&id!=null?[id]:[]))
  const colours=[...new Set(wall?.holds.map(h=>h.colour)??[])].sort()

  useEffect(()=>()=>{if(url.startsWith('blob:')) URL.revokeObjectURL(url)},[url])
  useEffect(()=>()=>{if(reference) URL.revokeObjectURL(reference)},[reference])
  useEffect(()=>()=>{camera.current?.getTracks().forEach(track=>track.stop()); connection.current?.close()},[])
  useEffect(()=>{if(kind==='camera'&&video.current&&camera.current) video.current.srcObject=camera.current},[kind,name])

  function stop(){
    generation.current++
    connection.current?.close()
    connection.current=null
    setBusy('')
  }

  function reset(){
    setPhotos([]);setPhotoStatus('')
    setUnmatchedPhotos([]);setMatchedPhotos([]);setPickingFrame(false)
    mediaGeneration.current++
    stop()
    camera.current?.getTracks().forEach(track=>track.stop())
    camera.current=null
    if(video.current)video.current.srcObject=null
    setWall(undefined);setRoute(undefined);setReference('');setHistory([]);setError('');setCorner(undefined)
    setShowLive(false);setResult(undefined);setTotals(undefined);timeline.current=[];setColour('');setMode('route')
    setReady(false);setUrl('');setName('')
  }

  function choose(file?:File){
    if(!file?.size) return
    reset()
    setKind(file.type.startsWith('video/') || /\.(mp4|mov|webm|m4v)$/i.test(file.name) ? 'video' : 'photo')
    setUrl(URL.createObjectURL(file));setName(file.name)
  }

  function sample(type:'photo'|'video'){
    reset();setKind(type);setName(type==='photo'?'ClimbInst sample':'The Way Up sample')
    setUrl('/api/sample/'+type)
  }

  async function startCamera(){
    reset()
    const token=mediaGeneration.current
    if(!navigator.mediaDevices?.getUserMedia){
      setError('Camera access requires HTTPS or localhost. You can still upload a clip.')
      return
    }
    try{
      const stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'},width:{ideal:1280}},audio:false})
      if(token!==mediaGeneration.current){stream.getTracks().forEach(track=>track.stop());return}
      camera.current=stream;setKind('camera');setName('Live camera');setShowLive(true)
      if(video.current) video.current.srcObject=stream
    }catch{if(token===mediaGeneration.current)setError('Could not open the camera. Check browser permissions or upload a clip.')}
  }

  async function calibrate(){
    const source=kind==='photo'?photo.current:video.current
    if(!source) return
    const token=++generation.current
    setBusy('Detecting holds');setError('')
    if(source instanceof HTMLVideoElement && kind==='video') source.pause()
    try{
      const frame=kind==='video' && source instanceof HTMLVideoElement
        ? await openingReference(source) : await jpeg(source)
      const response=await fetch('/api/wall',{method:'POST',body:frame})
      let data=await response.json()
      if(token!==generation.current)return
      if(!response.ok) throw Error(data.detail)
      let pending:WallPhoto[]=[]
      for(const file of photos){
        setBusy('Preparing '+file.name)
        pending.push({name:file.name,body:await referencePhoto(file,data.width,data.height)})
        if(token!==generation.current)return
      }
      let alignedFrames:string[]=[]
      const duration=source instanceof HTMLVideoElement ? source.duration : 0
      if(kind==='video' && pending.length && Number.isFinite(duration) && duration>0){
        const scan=document.createElement('video')
        scan.muted=true
        scan.preload='auto'
        const canvas=document.createElement('canvas')
        const count=Math.min(24,Math.max(3,Math.ceil(duration)))
        const times=Array.from({length:count},(_,i)=>duration*(i+.5)/count)
        const frames:Blob[]=[]
        try{
          await waitForVideo(scan,'loadeddata',()=>{scan.src=(source as HTMLVideoElement).currentSrc})
          for(let index=0;index<times.length;index++){
            if(token!==generation.current)return
            setBusy('Checking video frame '+(index+1)+' of '+times.length)
            await waitForVideo(scan,'seeked',()=>{scan.currentTime=times[index]})
            frames.push(await jpeg(scan,canvas,.82))
          }
        }finally{
          scan.removeAttribute('src');scan.load()
        }
        if(token!==generation.current)return
        setBusy('Matching photos to video')
        const search=await searchWallPhotos(data.wall_id,pending,frames)
        if(token!==generation.current)return
        data=search.wall
        alignedFrames=pending.flatMap((item,index)=>{
          const match=search.matches[index]
          return match==null?[]:[item.name+' ('+(match===-1?'reference view':clock(times[match]))+')']
        })
        pending=pending.filter((_,index)=>search.matches[index]==null)
      }else while(pending.length){
        const unmatched:typeof pending=[]
        for(const item of pending){
          setBusy('Aligning '+item.name)
          const extra=await fetch('/api/wall?parent='+encodeURIComponent(data.wall_id),{method:'POST',body:item.body})
          const updated=await extra.json()
          if(token!==generation.current)return
          if(extra.status===422){unmatched.push(item);continue}
          if(!extra.ok)throw Error(updated.detail)
          data=updated
        }
        const madeProgress=unmatched.length<pending.length
        pending=unmatched
        if(!madeProgress)break
      }
      setMatchedPhotos(alignedFrames);setUnmatchedPhotos(pending);setPickingFrame(false)
      updatePhotoStatus(pending,alignedFrames)
      setAutomatic(kind!=='photo');setWall(data);setRoute(blank(data));setHistory([]);setColour('');setCorner(undefined)
      setReference(URL.createObjectURL(frame));setShowLive(false);setResult(undefined);setTotals(undefined);timeline.current=[]
      setMode(data.holds.length ? 'route' : 'add')
    }catch(e){if(token===generation.current)setError(e instanceof Error?e.message:'Calibration failed.')}
    finally{if(token===generation.current)setBusy('')}
  }

  function updatePhotoStatus(pending:WallPhoto[],matched:string[]){
    setPhotoStatus(photos.length ? (photos.length-pending.length)+' of '+photos.length+' wall photos aligned.'
      +(matched.length?' Matched: '+matched.join(', ')+'.':'')
      +(pending.length?' No reliable match for '+pending.map(item=>item.name).join(', ')+'.':'') : '')
  }

  async function retryPhotos(){
    const player=video.current
    if(!player||!wall||!route||!unmatchedPhotos.length||player.seeking)return
    const token=++generation.current
    player.pause()
    const time=player.currentTime
    setError('');setBusy('Retrying unmatched photos')
    try{
      const frame=await jpeg(player)
      if(token!==generation.current)return
      const search=await searchWallPhotos(wall.wall_id,unmatchedPhotos,[frame])
      if(token!==generation.current)return
      const pending=unmatchedPhotos.filter((_,index)=>search.matches[index]==null)
      const matched=[...matchedPhotos,...unmatchedPhotos.flatMap((item,index)=>{
        const match=search.matches[index]
        return match==null?[]:[item.name+' ('+(match===-1?'reference view':clock(time))+')']
      })]
      setMatchedPhotos(matched);setUnmatchedPhotos(pending)
      updatePhotoStatus(pending,matched)
      if(search.wall.wall_id===wall.wall_id){
        setError('This frame did not align the remaining photos. Try another frame showing the same wall section.')
        return
      }
      const addedIds=new Set(search.wall.holds.map(hold=>hold.id))
      let nextId=Math.max(0,...addedIds,...route.manual.map(hold=>hold.id))+1
      const reassigned=new Map<number,number>()
      const manual=route.manual.map(hold=>{
        if(!addedIds.has(hold.id))return hold
        const id=nextId++
        reassigned.set(hold.id,id)
        return {...hold,id}
      })
      const remap=(ids:number[])=>ids.map(id=>reassigned.get(id)??id)
      setWall(search.wall)
      setRoute({...route,wall_id:search.wall.wall_id,manual,hold_ids:remap(route.hold_ids),
        start_ids:remap(route.start_ids),finish_ids:remap(route.finish_ids)})
      setHistory([]);setDiscovered([]);timeline.current=[];setResult(undefined);setTotals(undefined)
      if(!pending.length){setPickingFrame(false);setShowLive(false)}
    }catch(e){if(token===generation.current)setError(e instanceof Error?e.message:'Could not retry the photos.')}
    finally{if(token===generation.current)setBusy('')}
  }

  function change(next:Route){
    if(!route)return
    timeline.current=[];setResult(undefined);setTotals(undefined)
    setAutomatic(false)
    setHistory(h=>[...h.slice(-49),route]);setRoute(next)
  }
  function toggle(id:number){
    if(!route||running||showLive||mode==='add')return
    const flip=(list:number[])=>list.includes(id)?list.filter(n=>n!==id):[...list,id]
    const without=(list:number[])=>list.filter(n=>n!==id)
    const include=route.hold_ids.includes(id)?route.hold_ids:[...route.hold_ids,id]
    change({...route,
      hold_ids:mode==='route'?flip(route.hold_ids):include,
      start_ids:mode==='start'?flip(route.start_ids):without(route.start_ids),
      finish_ids:mode==='finish'?flip(route.finish_ids):without(route.finish_ids)})
  }
  function drawHold(event:React.MouseEvent<SVGSVGElement>){
    if(mode!=='add'||!wall||!route||showLive||running)return
    const matrix=event.currentTarget.getScreenCTM()
    if(!matrix)return
    const p=new DOMPoint(event.clientX,event.clientY).matrixTransform(matrix.inverse())
    const x=Math.round(p.x),y=Math.round(p.y)
    if(x<0||y<0||x>=wall.width||y>=wall.height)return
    if(!corner){setCorner([x,y]);return}
    const [a,b]=corner
    if(Math.abs(x-a)<2||Math.abs(y-b)<2)return
    const id=Math.max(0,...holds.map(h=>h.id))+1
    change({...route,hold_ids:[...route.hold_ids,id],manual:[...route.manual,{id,colour:'manual',polygon:[[a,b],[x,b],[x,y],[a,y]]}]})
    setCorner(undefined);setMode('route')
  }

  async function track(resumeAfterSeek=false){
    const player=video.current
    if(!wall||!player||!route)return
    const clip=kind==='video'
    const media=player
    connection.current?.close()
    const canvas=document.createElement('canvas')
    const token=++generation.current
    setBusy(kind==='camera'?'Tracking':'Analysing');setError('');setResult(undefined);setTotals(undefined)
    timeline.current=[];setShowLive(true);setFps(0)
    setDiscovered([])
    if(!resumeAfterSeek)void player.play().catch(()=>{})
    setAttemptKey(k=>k+1)
    const socket=new WebSocket(location.origin.replace(/^http/,'ws')+'/api/track')
    connection.current=socket
    try{
      await new Promise<void>((resolve,reject)=>{
        socket.onopen=()=>resolve()
        socket.onerror=()=>reject(Error('Could not connect to the tracking server.'))
        socket.onclose=()=>reject(Error('Tracking connection closed.'))
      })
      const init=receive(socket)
      socket.send(JSON.stringify({wall_id:wall.wall_id,automatic,route:route.hold_ids.length?route:null}))
      await init
      const start=performance.now()
      let last=-1
      setFps(0);setLatency(undefined);timings.current=[]
      for(let frame=0;token===generation.current;frame++){
        if(clip){
          // Wait for a new playback sample. If inference runs slow, sample
          // the current frame instead of building a queue of older frames.
          while(token===generation.current && !player.ended &&
            (player.seeking || player.currentTime<last+clipSampleInterval)){
            await new Promise(resolve=>setTimeout(resolve,16))
          }
          if(token!==generation.current || player.ended)break
        }
        const timestamp=clip?player.currentTime:(performance.now()-start)/1000
        last=timestamp
        // Wire format shared with FastAPI: little-endian float64 seconds followed by JPEG bytes.
        const packet=new ArrayBuffer(8)
        new DataView(packet).setFloat64(0,timestamp,true)
        const captured=performance.now()
        const image=await jpeg(media,canvas,.86)
        const encoded=performance.now()
        if(token!==generation.current)break
        const next=receive(socket)
        socket.send(new Blob([packet,image]))
        const data=await next
        // Capture-to-result time: JPEG encoding, upload, inference and the reply.
        const roundTrip=performance.now()-captured
        if(token!==generation.current)break
        timings.current.push({frame,seconds:timestamp,encode_ms:encoded-captured,round_trip_ms:roundTrip,server_ms:data.milliseconds})
        const recent=timings.current.slice(-50).map(t=>t.round_trip_ms)
        setLatency({median:percentile(recent,.5),p95:percentile(recent,.95)})
        if(data.added?.length)setDiscovered(previous=>[...previous,...data.added!])
        timeline.current.push({...data,climb:{...data.climb,holds:[]}})
        if(clip){
          if(!player.seeking)showFrame(player.currentTime)
        }else setResult(data)
        setFps((frame+1)*1000/Math.max(1,performance.now()-start))
        setTotals(data)
      }
    }catch(e){if(token===generation.current)setError(e instanceof Error?e.message:'Tracking failed.')}
    finally{
      socket.close()
      if(token===generation.current){connection.current=null;setBusy('')}
    }
  }

  useEffect(()=>{
    const media=video.current
    if(kind!=='video'||!showLive||pickingFrame||!media?.requestVideoFrameCallback)return
    let id:number
    const sync=(_:number,frame:VideoFrameCallbackMetadata)=>{
      if(!media.seeking)showFrame(frame.mediaTime)
      id=media.requestVideoFrameCallback(sync)
    }
    id=media.requestVideoFrameCallback(sync)
    return ()=>media.cancelVideoFrameCallback(id)
  },[kind,showLive,pickingFrame,url])

  function showFrame(time:number){
    const frames=timeline.current
    const sample=frames[sampleIndex(frames,time)]
    setResult(sample && time-sample.seconds<=maxOverlayAge ? sample : undefined)
  }

  function replay(){
    if(kind==='video'&&showLive&&!pickingFrame&&video.current)showFrame(video.current.currentTime)
  }
  const detection=totals?.detection
  const inferred=showLive && automatic ? result?.detection?.confirmed : null
  const selectedRoute=!!route && (showLive&&automatic
    ? !!inferred
    : !!colour || route.hold_ids.length<holds.length || !!route.start_ids.length)
  const hands=Object.entries(result?.contacts??{}).flatMap(([limb,[state,id]])=>
    limb.endsWith('_hand')&&state==='contact'&&id!=null?[id]:[])
  const suggestionOrigin=showLive?hands:route?.start_ids??[]
  const suggested=wall&&route&&selectedRoute&&suggestionOrigin.length&&(!showLive||result?.projection)
    ? nextHold(visibleHolds.flatMap(hold=>{
        if(!(inferred?hold.colour===inferred:route.hold_ids.includes(hold.id)))return []
        if(showLive && result?.visibility?.[hold.id]!=='visible')return []
        const projection=result?.secondary?.ids.includes(hold.id)?result.secondary.projection:result?.projection
        const points=hold.polygon.map(point=>project(point,showLive?projection:null))
        const centre:Point=[points.reduce((sum,p)=>sum+p[0],0)/points.length,points.reduce((sum,p)=>sum+p[1],0)/points.length]
        if(!centre.every(Number.isFinite)||centre[0]<0||centre[0]>=wall.width||centre[1]<0||centre[1]>=wall.height)return []
        return [{id:hold.id,centre}]
      }),suggestionOrigin,route.finish_ids,Math.min(wall.width,wall.height)*.24,active)
    : undefined
  const routeMessage=detection?.ambiguous
    ? 'Mixed contacts. Waiting for stronger evidence from distinct hand holds. You can also select manually.'
    : detection?.confirmed
      ? 'Confirmed '+detection.confirmed+' route · '+(detection.recovered?'consistent hand contacts':detection.matches+' matching follow-up holds')
      : detection?.candidate
        ? 'Possible '+detection.candidate+' route · '+detection.matches+' of 2 matches from '+detection.checked+' follow-up holds'
        : 'Waiting for a steady starting hand contact.'
  // Summary offered for saving once an analysis stops. Duration keeps null when
  // timing never started. The contact timeline keeps unknown limb states.
  const draft=cloudEnabled&&!running&&totals&&wall&&route?{
    title:(name||'Attempt')+' · '+new Date().toLocaleDateString(),
    route_colour:automatic?(detection?.confirmed??null):(colour||null),
    duration_seconds:totals.climb.duration,
    completed:totals.climb.completed!==null,
    summary:{source:'browser',certified:false,media:kind,
      calibration:{width:wall.width,height:wall.height,holds:wall.holds.length},
      route:{automatic,hold_ids:route.hold_ids,start_ids:route.start_ids,finish_ids:route.finish_ids},
      climb:totals.climb,possible_off_route:totals.off,first_hand_contact:totals.endpoints,processed_fps:fps,
      contacts:timeline.current.map(r=>({seconds:r.seconds,contacts:r.contacts,possible_contacts:r.possible_contacts}))}
  }:undefined
  const exportTimings=()=>{
    const rows=timings.current.map(t=>[t.frame,t.seconds.toFixed(3),t.encode_ms.toFixed(1),t.round_trip_ms.toFixed(1),t.server_ms].join(','))
    const csv=['frame,seconds,encode_ms,round_trip_ms,server_ms',...rows].join('\n')+'\n'
    const href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}))
    const link=document.createElement('a');link.href=href;link.download=(kind==='camera'?'live':'clip')+'-timings.csv';link.click()
    setTimeout(()=>URL.revokeObjectURL(href),1000)
  }
  const exportContacts=()=>{
    const samples=timeline.current.map(({seconds,contacts,possible_contacts,visibility})=>({
      seconds,contacts,possible_contacts,visibility
    }))
    const href=URL.createObjectURL(new Blob([JSON.stringify({climb:totals?.climb,samples},null,2)],{type:'application/json'}))
    const link=document.createElement('a');link.href=href;link.download='contacts.json';link.click()
    setTimeout(()=>URL.revokeObjectURL(href),1000)
  }
  const exportRoute=()=>{
    if(!route)return
    const href=URL.createObjectURL(new Blob([JSON.stringify(route,null,2)],{type:'application/json'}))
    const link=document.createElement('a');link.href=href;link.download='route.json';link.click()
    setTimeout(()=>URL.revokeObjectURL(href),1000)
  }
  const processing=busy==='Analysing'

  return <>
    <header><span className="brand"><i aria-hidden>▲</i> CRUX<span>VISION</span></span><span className="header-note">CLIMBING ANALYSIS</span></header>
    <main>
      <section className="intro"><p className="kicker">WALL & MOVEMENT</p><h1>Read the wall.</h1><p>Map your holds, set a route and review each move.</p></section>
      <div className="workspace">
        <section className="stage" aria-label="Media and wall overlay">
          {kind==='photo'&&url&&!reference&&<img ref={photo} src={url} alt="Uploaded climbing wall" onLoad={()=>setReady(true)} onError={()=>setError('This browser could not open the image.')}/>}
          {kind!=='photo'&&(url||camera.current)&&<video ref={video} src={url||undefined} muted={kind==='camera'} autoPlay={kind==='camera'} playsInline controls={kind==='video'&&(!reference||showLive)}
            hidden={!!reference&&!showLive} onLoadedData={()=>setReady(true)} onSeeking={()=>setResult(undefined)} onSeeked={()=>{if(processing)void track(true);else replay()}} onTimeUpdate={replay} onError={()=>setError('This browser cannot play this video. Try an H.264 MP4.')}/>}
          {reference&&!showLive&&<img src={reference} alt="Calibrated wall"/>}
          {!url&&!name&&<div className="empty"><span aria-hidden>◇</span><h2>Start with a wall view</h2><p>Choose a photo or clip with all relevant holds visible.</p></div>}
          {wall&&<svg className={showLive?'overlay passive':'overlay'} viewBox={'0 0 '+wall.width+' '+wall.height} aria-label="Climbing holds" onClick={drawHold}>
            <defs><clipPath id="wall-bounds"><rect width={wall.width} height={wall.height}/></clipPath></defs>
            <g clipPath="url(#wall-bounds)">{(!showLive||result?.projection)&&visibleHolds.map(h=>{
              const selected=inferred?h.colour===inferred:route?.hold_ids.includes(h.id)
              const outside=automatic?!!inferred && !selected && !['unknown','manual'].includes(h.colour):!selected && !!route?.hold_ids.length
              const start=route?.start_ids.includes(h.id), finish=route?.finish_ids.includes(h.id)
              const touching=showLive&&active.has(h.id)
              const stroke=suggested===h.id?'#fff':touching?(outside?'#ff6458':'#e7ff70'):start?'#65f0f3':finish?'#ff8bcf':selected?(pigments[h.colour]??'#bdff80'):showLive?'rgba(255,255,255,.32)':'transparent'
              const visibility=showLive?result?.visibility?.[h.id]:undefined
              if(visibility==='out-of-frame')return null
              const uncertain=visibility==='occluded'||visibility==='uncertain'
              const projection=result?.secondary?.ids.includes(h.id)?result.secondary.projection:result?.projection
              return <polygon key={h.id} data-suggested={suggested===h.id||undefined} points={h.polygon.map(pt=>project(pt,showLive?projection:null).join(',')).join(' ')} stroke={stroke} strokeWidth={suggested===h.id?5:undefined} strokeDasharray={uncertain?'6 4':undefined} fill={!uncertain&&(selected||touching)?stroke:'transparent'} fillOpacity={touching?.42:.18}
                role={showLive?undefined:'button'} aria-label={'Hold '+h.id+(start?' start':finish?' finish':'')} aria-pressed={showLive?undefined:!!selected} tabIndex={showLive?-1:0}
                onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();toggle(h.id)}}} onClick={()=>toggle(h.id)}/>
            })}</g>
            {corner&&!showLive&&<circle cx={corner[0]} cy={corner[1]} r="6" fill="#ecff84"/>}
            {showLive&&result&&<Skeleton sample={result} player={kind==='video'?video.current:null} frames={timeline.current}/>}
          </svg>}
        </section>
        <aside>
          <section className="card"><h2>Source</h2><div className="row">
            <label className="button">Choose media<input type="file" accept="image/*,video/*" disabled={!!busy} onChange={e=>{choose(e.target.files?.[0]);e.target.value=''}}/></label>
            <button disabled={!!busy} onClick={startCamera}>Camera</button>
            {kind==='camera'&&name&&<button onClick={reset}>Close camera</button>}
          </div>{name&&<p className="file-name">{name}</p>}{!name&&<div className="row samples"><button onClick={()=>sample("photo")}>Sample wall</button><button onClick={()=>sample("video")}>Sample clip</button></div>}
          {kind==='video'&&!reference&&<p>Start at zero to pick a sharp frame from the first two seconds, or scrub to choose your own wall view.</p>}
          {name&&kind!=='photo'&&!reference&&<div><label className="button">Add wall photos<input type="file" accept="image/*" multiple disabled={!!busy} onChange={e=>{
            const files=Array.from(e.target.files??[])
            if(files.length>3){setError('Select up to three wall photos.');e.target.value='';return}
            setPhotos(files);setError('');e.target.value=''
          }}/></label><p>{photos.length?photos.map(f=>f.name).join(', '):'Optional: choose up to three overlapping views of the same wall. Filenames can differ.'}</p>{!!photos.length&&<button disabled={!!busy} onClick={()=>setPhotos([])}>Clear photos</button>}</div>}
          {photoStatus&&<p role="status">{photoStatus}</p>}
          {kind==='video'&&wall&&unmatchedPhotos.length>0&&(!pickingFrame
            ? <button disabled={!!busy} onClick={()=>{
                video.current?.pause();setPickingFrame(true);setShowLive(true);setResult(undefined);setError('')
              }}>Pick a frame and retry</button>
            : <div>
                <p>Scrub to a clear view of the same wall section as the unmatched photos.</p>
                <button className="primary" disabled={!!busy} onClick={retryPhotos}>Retry unmatched photos</button>
                <button disabled={!!busy} onClick={()=>{setPickingFrame(false);setShowLive(false);setError('')}}>Cancel retry</button>
              </div>)}
          {name&&!showLive&&<p className="notice">{disclaimer}</p>}
          {reference&&kind!=='photo'&&!running&&!pickingFrame&&<button onClick={()=>{setShowLive(!showLive);setCorner(undefined)}}>{showLive?'Edit wall map':'Show video'}</button>}
          <button className="primary" disabled={!ready||!!busy||pickingFrame||!!reference&&!showLive} onClick={calibrate}>Detect holds</button>
          {kind!=='photo'&&wall&&<button className={running?'':'primary'} disabled={pickingFrame||!!busy&&!running} onClick={()=>{if(running)stop();else void track()}}>{running?'Stop analysis':kind==='camera'?'Track live':'Analyse clip'}</button>}
          {wall&&kind!=='photo'&&<label className="auto"><input type="checkbox" checked={automatic} disabled={running} onChange={e=>{
            setAutomatic(e.target.checked);setResult(undefined);setTotals(undefined);timeline.current=[]
          }}/> Detect route from hand contacts</label>}
          {automatic&&wall&&kind!=='photo'&&<p aria-live="polite">{totals?routeMessage:'The starting colour needs two matches among the next three distinct raised hand placements. Off-route checks wait for confirmation. Editing holds switches to manual selection.'}</p>}
          {automatic&&detection?.confirmed&&<p>Wrong colour? Select Edit wall map after analysis, choose the route colour and analyse again.</p>}
          {showLive&&result?.visibility&&<p>{['visible','occluded','out-of-frame','uncertain'].map(state=>Object.values(result.visibility!).filter(value=>value===state).length+' '+state).join(' · ')}. Dashed outlines indicate occluded or uncertain holds.</p>}
          {showLive&&result&&<p role="status">{result.projection?'Tracking wall movement':'Wall alignment lost. Contact estimates paused until the same wall is visible again.'}</p>}
          {busy&&!processing&&<p role="status">{busy}{totals&&' · '+totals.seconds.toFixed(1)+' s analysed'}</p>}
          {processing&&<p role="status">{totals?'Tracking near '+clock(totals.seconds):'Connecting to tracker…'}. Seeking starts a new tracking segment.</p>}
          {error&&<p role="alert">{error}</p>}</section>
          {wall&&route&&<section className="card"><h2>Route editor <small>{route.hold_ids.length} / {holds.length} holds</small></h2>
            <p>{suggested!==undefined?<>Suggested next hold <strong>#{suggested}</strong> · white outline. Based on image distance.</>
              :selectedRoute?(suggestionOrigin.length?'No nearby next hold found.':showLive?'Waiting for a visible hand placement on the route.':'Mark a start hold to get a next-hold suggestion.')
              :'Select a route for next-hold suggestions.'}</p>
            <fieldset disabled={running||showLive}><label>Route colour <select value={colour} onChange={e=>{const c=e.target.value;setColour(c);setCorner(undefined);change({...route,hold_ids:holds.filter(h=>!c||h.colour===c).map(h=>h.id),start_ids:[],finish_ids:[]})}}><option value="">All holds</option>{colours.map(c=><option key={c}>{c}</option>)}</select></label>
            <label>Edit mode <select value={mode} onChange={e=>{setMode(e.target.value);setCorner(undefined)}}><option value="route">Route membership</option><option value="start">Start holds</option><option value="finish">Finish holds</option><option value="add">Add missed hold</option></select></label>
            <p>Mark finish holds to check completion. Both hands must stay on marked finishes for one second. Timing begins on a marked start, or the first hand contact if none is marked.</p>
            <p>{mode==='add'?(corner?'Tap the opposite corner.':'Tap two corners to outline a missed hold.'):'Tap an outline to edit it. Cyan marks starts and pink marks finishes.'}</p>
            <div className="row"><button disabled={!history.length} onClick={()=>{timeline.current=[];setResult(undefined);setTotals(undefined);setRoute(history.at(-1));setHistory(history.slice(0,-1));setColour('');setCorner(undefined)}}>Undo</button><button disabled={!route.hold_ids.length} onClick={exportRoute}>Save route</button></div></fieldset></section>}
          {totals&&<section className="card"><h2>Attempt review</h2>
            <p role="status">{totals.climb.status}{totals.climb.off.length>0?' · Review possible off-route contacts':''}</p>
            <dl>
              <div><dt>Climb time</dt><dd>{totals.climb.duration===null?'—':totals.climb.duration.toFixed(1)+' s'}</dd></div>
              <div><dt>Unique holds</dt><dd>{totals.climb.holds.length}</dd></div>
              <div><dt>Placements</dt><dd>{totals.climb.placements}</dd></div>
              <div><dt>Possible off-route</dt><dd>{(automatic?!!detection?.confirmed:!!route?.hold_ids.length)?totals.climb.off.length:'—'}</dd></div>
              <div><dt>Server processing</dt><dd>{result?.milliseconds??totals.milliseconds} ms</dd></div>
              <div><dt>Capture to result</dt><dd>{latency?latency.median.toFixed(0)+' ms':'—'}</dd></div>
              <div><dt>Finish timestamp</dt><dd>{totals.climb.completed===null?'—':totals.climb.completed.toFixed(1)+' s'}</dd></div>
            </dl>
            <details><summary>Hold usage ({totals.climb.holds.length})</summary>
              {totals.climb.holds.map(h=><p key={h.id}><strong>#{h.id}</strong> · {h.seconds.toFixed(1)} s · {h.placements} placements
                {totals.climb.off.includes(h.id)?' · Possible off-route':''}<br/>
                {Object.entries(h.limbs).map(([limb,count])=>limb.replace('_',' ')+' × '+count).join(', ')}</p>)}
            </details>
            <p>{fps.toFixed(1)} frames processed per second{kind==='video'&&' · following playback'}</p>
            {totals.climb.unverified_samples!==undefined&&<p>{totals.climb.unverified_samples} limb observations were possible or unobservable and excluded from scoring.</p>}
            {!running&&<button onClick={exportContacts}>Download contact evidence (JSON)</button>}
            {!running&&timings.current.length>0&&<button onClick={exportTimings}>Download timings (CSV)</button>}
            {!running&&cloudEnabled&&draft&&<SaveAttempt key={attemptKey+'-'+(session?.user.id??'')} session={session} draft={draft} onSaved={()=>setSavedCount(n=>n+1)}/>}
            <p>First hand contact · Start {totals.endpoints.start?.toFixed(1)??'—'} · Finish {totals.endpoints.finish?.toFixed(1)??'—'} (seconds)</p>
            <ul>{Object.entries(result?.contacts??{}).map(([limb,[state,id]])=><li key={limb}>{limb.replace('_',' ')} <strong>{result?.possible_contacts?.[limb]?('Possible #'+result.possible_contacts[limb].hold+' ('+result.possible_contacts[limb].reason+')'):id==null?(state==='unknown'?'Unobservable':state):'#'+id}</strong></li>)}</ul><p>Review estimated contacts against the footage.</p><p className="notice">{disclaimer}</p></section>}
          <Account session={session}/>
          <History key={session?.user.id} session={session} refresh={savedCount}/>
        </aside>
      </div>
    </main>
  </>
}
createRoot(document.getElementById('root')!).render(<App/>)

type HoldPosition = {id:number; centre:[number,number]}

export function nextHold(
  holds:HoldPosition[], fromIds:number[], finishIds:number[], reach:number,
  occupied:ReadonlySet<number>,
):number|undefined {
  const starts=holds.filter(hold=>fromIds.includes(hold.id))
  if(!starts.length || starts.some(hold=>finishIds.includes(hold.id)))return

  function moveCost(from:HoldPosition,to:HoldPosition){
    const horizontal=to.centre[0]-from.centre[0]
    const down=to.centre[1]-from.centre[1]
    const distance=Math.hypot(horizontal,down)
    if(distance<=0 || distance>reach)return Infinity
    return distance+Math.max(0,down)*2
  }

  // Work backwards from each visible finish to find the cheapest remaining path.
  const costs=new Map<number,number>()
  if(finishIds.length){
    const remaining=new Map(holds.filter(hold=>!fromIds.includes(hold.id)).map(hold=>[hold.id,hold]))
    for(const hold of holds)if(finishIds.includes(hold.id))costs.set(hold.id,0)
    while(remaining.size){
      let closest:HoldPosition|undefined
      let cost=Infinity
      for(const hold of remaining.values()){
        const distance=costs.get(hold.id)??Infinity
        if(distance<cost){closest=hold;cost=distance}
      }
      if(!closest)break
      remaining.delete(closest.id)
      for(const hold of remaining.values()){
        const candidate=cost+moveCost(hold,closest)
        if(candidate<(costs.get(hold.id)??Infinity))costs.set(hold.id,candidate)
      }
    }
  }

  let best:number|undefined
  let score=Infinity
  for(const hold of holds){
    if(fromIds.includes(hold.id)||occupied.has(hold.id))continue
    for(const from of starts){
      const rise=from.centre[1]-hold.centre[1]
      if(!finishIds.length && rise<reach*.08)continue
      const move=moveCost(from,hold)
      const remaining=finishIds.length?(costs.get(hold.id)??Infinity):0
      const candidate=move+remaining
      if(candidate<score){score=candidate;best=hold.id}
    }
  }
  return best
}

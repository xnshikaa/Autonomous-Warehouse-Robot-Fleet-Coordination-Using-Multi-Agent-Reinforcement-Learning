# Concurrent-visitor load check: python scripts/load_test.py <sessions> <fleet_size> <seconds>
# Each visitor creates a QMIX session at 20 steps/s over REST + WebSocket and restarts finished episodes.
import asyncio, json, sys, time, urllib.request, os
import websockets
B="http://127.0.0.1:8000"
def post(path, body):
    req=urllib.request.Request(B+path, data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(req).read())
async def visitor(i, n, stats):
    s=post("/api/sessions", {"fleet_size":n,"algorithm":"QMIX","speed":20})
    sid=s.get("sessionId") or s.get("id") or s["session"]["id"]
    async with websockets.connect(f"ws://127.0.0.1:8000/ws/sessions/{sid}", max_size=None) as ws:
        await ws.send(json.dumps({"type":"start"}))
        t0=time.time(); frames=0
        while time.time()-t0<float(sys.argv[3]):
            try:
                m=json.loads(await asyncio.wait_for(ws.recv(), 1.0))
            except asyncio.TimeoutError:
                continue
            if m.get("type")!="state": continue
            frames+=1
            if m.get("status")=="finished":   # keep the load continuous: new episode
                await ws.send(json.dumps({"type":"reset"})); await ws.send(json.dumps({"type":"start"}))
        stats.append(frames/(time.time()-t0))
async def main():
    k,n=int(sys.argv[1]),int(sys.argv[2]); stats=[]
    await asyncio.gather(*(visitor(i,n,stats) for i in range(k)))
    print(f"{k} sessions N={n} @20 steps/s requested: frames/s per session min {min(stats):.1f} mean {sum(stats)/len(stats):.1f}")
asyncio.run(main())

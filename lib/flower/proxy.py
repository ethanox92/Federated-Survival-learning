import argparse, asyncio, json, signal, time
import sys

ap = argparse.ArgumentParser()
ap.add_argument('--lat-ms', type=float, required=True)
ap.add_argument('--upstream', required=True)
ap.add_argument('--listen', required=True)
ap.add_argument('--stats', required=True)
a = ap.parse_args()
L = a.lat_ms / 1000.0
UH, UP = a.upstream.split(':'); UP = int(UP)
PORTS = [int(x) for x in a.listen.split(',')]
stats = {i: dict(up_bytes=0, down_bytes=0, up_chunks=0, down_chunks=0, connections=0) for i in range(len(PORTS))}


async def pipe(reader, writer, fleet, key):
    q = asyncio.Queue()

    async def delayed_writer():
        while True:
            due, data = await q.get()
            if data is None:
                break
            dt = due - time.monotonic()
            if dt > 0:
                await asyncio.sleep(dt)
            writer.write(data)
            await writer.drain()
        try:
            writer.close()
        except Exception:
            pass
    w = asyncio.create_task(delayed_writer())
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            stats[fleet][key + '_bytes'] += len(data); stats[fleet][key + '_chunks'] += 1
            await q.put((time.monotonic() + L, data))
    except (ConnectionResetError, BrokenPipeError):
        pass
    await q.put((time.monotonic() + L, None))
    try:
        await w
    except (ConnectionResetError, BrokenPipeError):
        pass


def handler(fleet):
    async def h(cr, cw):
        stats[fleet]['connections'] += 1
        try:
            ur, uw = await asyncio.open_connection(UH, UP)
        except OSError:
            cw.close(); return
        await asyncio.gather(pipe(cr, uw, fleet, 'up'), pipe(ur, cw, fleet, 'down'))
    return h


def dump():
    json.dump(dict(lat_ms=a.lat_ms, ports=PORTS, fleets=stats), open(a.stats, 'w'))


async def main():
    servers = [await asyncio.start_server(handler(i), '127.0.0.1', p) for i, p in enumerate(PORTS)]
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    if sys.platform != "win32":
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
    while not stop.is_set():
        dump()
        try:
            await asyncio.wait_for(stop.wait(), 0.5)
        except asyncio.TimeoutError:
            pass
    dump()
    for s in servers:
        s.close()

asyncio.run(main())

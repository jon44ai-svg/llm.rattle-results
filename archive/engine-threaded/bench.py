import subprocess, resource, time, sys, pathlib
Q3 = pathlib.Path('ids_q3.txt').read_text().split()
Q1 = pathlib.Path('../tokenizer-real/ids_q1.txt').read_text().split()
def run(name, prompt, gen, *args):
    csv = ','.join(prompt)
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.time()
    with open(f'{name}.txt','w') as f:
        rc = subprocess.run(['./engine_threaded','/home/hatch/workspace/models/Qwen3-0.6B-Q4_K_M.gguf',csv,str(gen)]+[str(a) for a in args],
                            stdout=f, stderr=subprocess.STDOUT, timeout=180).returncode
    wall = time.time()-t0
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    user = after.ru_utime-before.ru_utime; sys_ = after.ru_stime-before.ru_stime
    load = pathlib.Path('/proc/loadavg').read_text().split()[:3]
    print(f"== {name} gen={gen} args={args} exit={rc} wall={wall:.1f} user={user:.1f} sys={sys_:.1f} cpu/wall={(user+sys_)/wall:.2f} load={load}", flush=True)
    for line in pathlib.Path(f'{name}.txt').read_text().splitlines():
        if line.startswith(('checksum','timing','pool ')): print(' ',line, flush=True)
if __name__ == '__main__':
    # spec: name:prompt:gen:arg,arg,...
    for spec in sys.argv[1:]:
        name,prompt,gen,args = spec.split(':')
        run(name, Q3 if prompt=='q3' else Q1, int(gen), *[int(a) for a in args.split(',') if a])

import subprocess
import time
import torch
import sys
import getpass
from pathlib import Path


def local_launcher(commands):
    """Launch commands serially on the local machine."""
    for cmd in commands:
        subprocess.call(cmd, shell=True)


def dummy_launcher(commands):
    """
    Doesn't run anything; instead, prints each command.
    Useful for testing.
    """
    for cmd in commands:
        print(f'Dummy launcher: {cmd}')


def multi_gpu_launcher(commands):
    """
    Launch commands on the local machine, using all GPUs in parallel.
    """
    print('WARNING: using multi_gpu_launcher.')
    n_gpus = torch.cuda.device_count()
    procs_by_gpu = [None] * n_gpus

    while len(commands) > 0:
        for gpu_idx in range(n_gpus):
            proc = procs_by_gpu[gpu_idx]
            if (proc is None) or (proc.poll() is not None):
                # Nothing is running on this GPU; launch a command.
                cmd = commands.pop(0)
                new_proc = subprocess.Popen(f'CUDA_VISIBLE_DEVICES={gpu_idx} {cmd}', shell=True)
                procs_by_gpu[gpu_idx] = new_proc
                break
        time.sleep(1)

    # Wait for the last few tasks to finish before returning
    for p in procs_by_gpu:
        if p is not None:
            p.wait()


def slurm_launcher(commands, output_dirs, max_slurm_jobs=12):
    for output_dir, cmd in zip(output_dirs, commands):
        # Check if command includes job name
        job_name = None
        if '--job-name' in cmd:
            parts = cmd.split('--job-name')
            if len(parts) > 1:
                job_name_part = parts[1].strip().split()
                if job_name_part:
                    job_name = job_name_part[0]
        
        block_until_running(max_slurm_jobs, getpass.getuser(), job_name)
        # out_str = subprocess.call(cmd, shell=True)
        out_str = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE).stdout.decode(sys.stdout.encoding)
        print(out_str.strip())
        if output_dir:
            try:
                job_id = int(out_str.split(' ')[-1])
            except (IndexError, ValueError, AttributeError):
                print("Error in Slurm submission, exiting.")
                sys.exit(0)

            (Path(output_dir)/'job_id').write_text(str(job_id))


def get_slurm_jobs(user, job_name=None):
    # returns a list of jobs IDs for (queued and waiting, running)
    cmd = ['squeue -u ' + user]
    if job_name:
        cmd[0] += f' -n {job_name}'
    out = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE).stdout.decode(sys.stdout.encoding)
    a = list(filter(lambda x: len(x) > 0, map(lambda x: x.split(), out.split('\n'))))
    queued, running = [], []
    for i in a:
        if i[0].isnumeric():
            if i[4].strip() == 'PD':
                queued.append(int(i[0]))
            else:
                running.append(int(i[0]))
    return queued, running


def block_until_running(n, user, job_name=None):
    while True:
        queued, running = get_slurm_jobs(user, job_name)
        if len(queued) + len(running) < n:
            time.sleep(2)
            return True
        else:
            time.sleep(10)   


REGISTRY = {
    'local': local_launcher,
    'dummy': dummy_launcher,
    'multi_gpu': multi_gpu_launcher,
    'slurm': slurm_launcher
}

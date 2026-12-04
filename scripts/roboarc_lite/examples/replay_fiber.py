"""Run a corrected Fiber Bundling 09 archive on its recorded PhysX scene from seed zero."""
import argparse
from contextlib import ExitStack
import gzip
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil

from scripts.roboarc_lite import replay
from scripts.roboarc_lite.catalog import file_sha256, puzzle_files, verify_puzzle
from scripts.roboarc_lite.media.capture import PhysXRecorder, reference_stride
from task.RoboDojo.tasks.roboarc_lite import roboarc_lite


def controls(source, instance, trajectory):
    alias = 'fiber-bundling-09'
    pins = json.loads((source / 'scripts/roboarc/assets.json').read_text())
    scene = verify_puzzle(instance, instance.name, puzzle_files(pins, instance.name),
                          pins['instances'][instance.name]['instance_sha256'])
    tests = source / 'tasks' / f'roboarc-{alias}-i01-privileged/tests'
    loader = source / 'scripts/roboarc/shared/rcb_topogym.py'
    if file_sha256(loader) != json.loads((tests / 'runtime_binding.json').read_text())['tooling_sha256']:
        raise ValueError('Released action loader differs')
    spec = importlib.util.spec_from_file_location('roboarc_fiber_submission', loader)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    limit = re.search(r'^ENV RCB_MAX_STEPS=(\d+)(?:\s|$)', (tests / 'Dockerfile').read_text(), re.MULTILINE)
    if limit is None:
        raise ValueError('Missing released action limit')
    reader.MAX_STEPS = int(limit.group(1))
    actions, _ = reader.load_trajectory(str(trajectory), scene['task'], scene['action_dim'], layout=scene['action_layout'])
    return actions, scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('roboarc', 'instances', 'trajectory', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--no-video', action='store_true')
    parser.add_argument('--contact-wrenches', action='store_true')
    args = parser.parse_args()
    alias = 'fiber-bundling-09'
    instance = args.instances.resolve() / (alias + '-i01')
    output = args.out.resolve()
    output.mkdir(parents=True)
    submission = output / 'submitted.npz'
    with args.trajectory.open('rb') as original, submission.open('xb') as copied:
        shutil.copyfileobj(original, copied)
    digest = file_sha256(submission)
    actions, scene = controls(args.roboarc, instance, submission)
    stride = reference_stride(scene['control_hz'], len(actions))
    root = Path(replay.__file__).resolve().parents[2]
    identity = replay.code_identity(root, output)
    replay.dump(output / 'launch.json', dict(task=alias, seed=scene['seed'], from_home=True, source_checkpoint=0,
                runtime=identity['sha256'], runner_sha256=file_sha256(Path(__file__)), requested_rows=len(actions),
                input_sha256=digest, action_origin='specified_trajectory', capture_stride=stride,
                instance_file_sha256=file_sha256(instance / 'instance.json')))
    roboarc_lite.prepare_runtime(instance, args.roboarc)
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True, multi_gpu=False, active_gpu=int(os.getenv('ROBOARC_ISAAC_GPU', '0')),
                             physics_gpu=0, disable_viewport_updates=True, create_new_stage=False,
                             limit_cpu_threads=3, extra_args=['--/physics/numThreads=1']))
    exit_code = 1
    try:
        with ExitStack() as stack:
            env = roboarc_lite(instance, args.roboarc, app)
            stack.callback(env.close)
            env.reset()
            obs = env.observe()
            identity['model_compiler'] = replay.model_compiler_identity()
            identity['loaded_files'] = replay.loaded_files(root, identity)
            replay.dump(output / 'code_identity.json', identity)
            recorder = None
            if not args.no_video:
                from task.RoboDojo.roboarc_lite.visuals import bind
                description = dict(env.describe())
                description['visuals'] = bind(env, instance, output / 'textures')
                replay.dump(output / 'scene.json', description)
                recorder = stack.enter_context(PhysXRecorder(env, output))
            if args.contact_wrenches:
                from task.RoboDojo.roboarc_lite.core.contact_wrenches import ContactWrenchStream
                stack.enter_context(ContactWrenchStream(env, output / 'contact_wrenches.jsonl.gz'))
            log = stack.enter_context(gzip.open(output / 'states.jsonl.gz', 'xt', compresslevel=1))
            for step in range(len(actions) + 1):
                if step:
                    obs = env.step(actions[step-1])
                if obs['step'] != step:
                    raise RuntimeError('Control clock differs')
                row = {key: obs[key] for key in ('step','physics_step','sim_time','grade','status','failure',
                       'joint_positions','joint_velocities','joint_efforts','active_grasp_welds')}
                if step:
                    row.update(requested_controls=actions[step-1], applied_controls=env.operator._targets)
                terminal = obs['status'] != 'running' or step == len(actions)
                if terminal or step % stride == 0:
                    row['metrics'] = obs['metrics']
                    if recorder is not None:
                        recorder.capture(obs)
                if terminal or step % 200 == 0:
                    replay.dump(output/'progress.json', dict(step=step, status=obs['status'], grade=obs['grade']))
                log.write(json.dumps(row, default=replay.jsonable, separators=(',',':'), allow_nan=False) + '\n')
                if terminal:
                    break
            replay.dump(output / 'result.json',dict(task=alias, seed=scene['seed'], from_home=True, source_checkpoint=0,
                        input_sha256=digest, input_rows=len(actions), executed_rows=step, physics_steps=obs['physics_step'],
                        sim_time_s=obs['sim_time'], status=obs['status'], grade=obs['grade'], failure=obs['failure'],
                        metrics=obs['metrics']))
        exit_code = 0
    except BaseException:
        import traceback
        (output/'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        app.close(exit_code=exit_code)


if __name__ == '__main__':
    main()

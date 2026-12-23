# SOL: Speed-of-Light CUDA

**A CUDA kernel that runs is not the same as a CUDA kernel that is fast.**

Thirty lessons, one scoreboard. You check every kernel against a reference, score it as a percentage of your GPU's speed of light, and add it to **nano-infer**, a small inference engine you build along the way.

[![full course: 30 lessons](https://img.shields.io/badge/full_course-30_lessons-D92B21?style=flat-square)](https://learncuda.substack.com/p/sol-speed-of-light-cuda-the-curriculum?utm_source=github&utm_medium=readme&utm_campaign=sol-speed-of-light-cuda) [![Substack: GPU Unboxed](https://img.shields.io/badge/Substack-GPU_Unboxed-FF6719?style=flat-square)](https://learncuda.substack.com/?utm_source=github&utm_medium=readme&utm_campaign=sol-speed-of-light-cuda)

### [See the full curriculum →](https://learncuda.substack.com/p/sol-speed-of-light-cuda-the-curriculum?utm_source=github&utm_medium=readme&utm_campaign=sol-speed-of-light-cuda)

**Who it is for:** Engineers who can write a kernel and now want to know how far it is from the hardware limit.

## Start with the first 3 lessons

| | Lesson | Code |
|---|---|---|
| **Day 1** | Speed of Light: Scoring a Kernel Against Its Roofline | [`lesson-01/`](lesson-01) |
| **Day 2** | solbench v1: Verified, Median-of-N Timing | In the course |
| **Day 3** | Five Ways a Benchmark Lies | In the course |

No GPU? Each lesson's code also runs and passes its tests on a CPU, so you can start on any laptop. Day 1 is in this repo; subscribe to get the next lessons.

## Run it now

You need: Python 3.

```bash
git clone https://github.com/sysdr/sol-speed-of-light-cuda.git
cd sol-speed-of-light-cuda/lesson-01/code
pip install -r requirements.txt
python -m pytest -v
python main.py
```

New to CUDA? Start with the 104-lesson [Hands-On CUDA course](https://learncuda.substack.com/?utm_source=github&utm_medium=readme&utm_campaign=sol-speed-of-light-cuda), with its first lessons' code in [sysdr/cuda](https://github.com/sysdr/cuda).

## Get the full course

### [Subscribe to GPU Unboxed on Substack →](https://learncuda.substack.com/subscribe?utm_source=github&utm_medium=readme&utm_campaign=sol-speed-of-light-cuda)

---

By [SystemDR](https://systemdrd.com/?utm_source=github&utm_medium=readme&utm_campaign=sol-speed-of-light-cuda): hands-on courses in system design, distributed systems and AI engineering. You build the system, run it and break it. [All courses](https://systemdrd.com/courses/?utm_source=github&utm_medium=readme&utm_campaign=sol-speed-of-light-cuda) · [Free lessons](https://systemdrd.com/trial-lessons/?utm_source=github&utm_medium=readme&utm_campaign=sol-speed-of-light-cuda)

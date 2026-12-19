# Building Drok's models on a rented cloud GPU

For Jon, 19 December 2026. This builds Drok, Drok Lite and Drok Phone on a rented GPU and gets
phase 1 of the inscription batch ready. Nothing in it inscribes, broadcasts or spends DOGE.

Everything is done in your browser; nothing is installed on your laptop.

## What it costs

RunPod lists an RTX 4090 (24 GB) at $0.89 an hour on its Secure Cloud, billed by the second
([RunPod's RTX 4090 page](https://www.runpod.io/gpu-models/rtx-4090), checked 19 December
2026). Any GPU with 24 GB or more works; with 16 GB it also works, and with 8 to 12 GB add
`--small-gpu` to the build command.

My estimates, not measured:

| Run | Time | Cost at $0.89 an hour |
|---|---|---|
| Smoke test (part 1) | about 15 minutes | under $1 |
| Full build (part 2) | about 3 to 5 hours | about $3 to $5 |

Storage is billed while the pod exists, so stop and delete it when you're done (step 9).

## Part 1: smoke test (do this now)

This runs every step on the real SmolLM2 with tiny settings, so we learn whether the real
model converts and trains before spending hours. It uses the placeholder canon, so its models
are not for release.

1. **Get the code.** Download `drok-build.zip` from this task.
2. **Make a RunPod account** at runpod.io and add a little credit ($10 is plenty).
3. **Start a pod.** In RunPod, open Pods, then Deploy. Pick an RTX 4090 (or any GPU with 24 GB),
   choose the "Runpod PyTorch" template, and set the volume disk to 50 GB. Deploy.
4. **Open it.** When the pod is running, press Connect, then open Jupyter Lab.
5. **Upload the code.** In Jupyter Lab's file panel on the left, open the `workspace` folder and
   drag `drok-build.zip` into it.
6. **Open a terminal** (File, New, Terminal) and paste:

   ```
   cd /workspace && unzip -o drok-build.zip && cd drok
   apt-get update && apt-get install -y build-essential zip
   pip install numpy safetensors huggingface_hub datasets tokenizers
   python tools/build_models.py --work build/smoke --canon "canon/fixture/*.txt" --general-tokens 2000000 --chat-convs 2000 --tune-steps 20 --phone-steps 50 2>&1 | tee smoke.log
   ```

7. **Send me the log.** When it stops, download `drok/smoke.log` from the file panel (right-click,
   Download) and attach it in this task, or paste its last 40 lines. I'll check that the real
   tokenizer matched, the conversion worked, and the sizes and fees came out as planned.

Keep the pod if you'll do part 2 soon; otherwise stop and delete it (step 9).

## Part 2: full build (after the canon is ready)

The build refuses to start the tune without the real canon texts in `canon/`, so this waits on
the canon.

8. With the canon files in `canon/` (I'll send an updated `drok-build.zip` that includes them),
   run in the pod's terminal:

   ```
   cd /workspace/drok
   nohup python tools/build_models.py --work build/v1 --canon "canon/*.txt" > build.log 2>&1 &
   tail -f build.log
   ```

   `nohup` keeps it running if you close the browser tab. Open a terminal later and run
   `tail -f /workspace/drok/build.log` to watch it. If it stops partway, rerun the same command
   with `--from` and the step's name (for example `--from phone`); finished steps aren't redone.

   When it finishes, zip the results and download them:

   ```
   cd /workspace/drok && zip -r drok-v1.zip build/v1/release build/v1/models.json build/v1/*.drokw build.log
   ```

   Then download `drok/drok-v1.zip` from the file panel. It's about 270 MB. Keep it safe: it is
   exactly what gets inscribed.

9. **Stop paying.** In RunPod, stop the pod, then delete it (Terminate). Deleting removes its
   disk, so download anything you want to keep first.

## If something goes wrong

- **"tokenizers disagree"** in the data step: the converted tokenizer doesn't match Hugging
  Face's on some text. Nothing is written. Send me the log.
- **"CUDA out of memory"**: add `--small-gpu` to the build command and rerun with `--from` the
  step that failed.
- **Download errors from Hugging Face**: rerun; the download and data steps can be repeated.

# Training guide

This guide walks you through training the two FutbolEye models on Google Colab's free T4 GPU and publishing them to the Hugging Face Hub. You do not need ML experience. You follow the steps and run the cells in `notebooks/train_colab.ipynb`.

[Open the notebook in Colab](https://colab.research.google.com/github/francoMarini/futbol-eye/blob/main/notebooks/train_colab.ipynb)

The two models are a player and ball detector (YOLO26s) and a pitch keypoint model (YOLO26n-pose). The training data is publicly available on Roboflow Universe under CC BY 4.0. The code and the published weights are licensed AGPL-3.0-only, so anyone who uses the weights in a network service must offer their source under the same licence.

## Before you start

Everything here is free and needs no credit card.

### 1. Create the accounts and tokens

You need three accounts. Keep each token somewhere safe until step 3, and never paste a token into the repository, the notebook or a chat.

1. Roboflow: sign up at https://roboflow.com. Open your workspace, go to Settings, then API Keys (the "Roboflow API" page), and copy the private API key. It downloads the datasets.
2. Weights & Biases (W&B): sign up at https://wandb.ai. Your key is on https://wandb.ai/authorize. It records the training curves.
3. Hugging Face: sign up at https://huggingface.co. Go to Settings, then Access Tokens (https://huggingface.co/settings/tokens) and create a token with the Write role. It uploads the models.

### 2. Create the W&B project

In W&B, click "Create new project", name it `futbol-eye` and set its visibility to Public. The configs use this project name, and a public project lets readers open the training curves linked from the model cards.

### 3. Add the Colab Secrets

Open the notebook in Colab. In the left sidebar, click the key icon (Secrets). Add three secrets with exactly these names and your tokens as values:

- `ROBOFLOW_API_KEY`
- `WANDB_API_KEY`
- `HF_TOKEN`

For each one, switch on the "Notebook access" toggle. Without it the notebook cannot read the secret.

### 4. Choose the T4 runtime

In Colab, open Runtime, then Change runtime type, select T4 GPU and save. The notebook's first cell checks this and shows the GPU table.

### 5. Point the configs at your Hugging Face account

`configs/train/detect.yaml` and `configs/train/pitch.yaml` currently say `hf_repo: futbol-eye/detector` and `hf_repo: futbol-eye/pitch-keypoints`. The first part is the Hub namespace, which must be your own username (or an organization you own), because you can only upload to your own namespace. The command line has no option to override it.

Edit both files so they read `<your-username>/detector` and `<your-username>/pitch-keypoints`, and commit the change to `main`. The notebook clones the repository at the tag `train-v1`, and that tag is created after the milestone is merged, so do this edit before the tag is created. If the tag already exists, move it to the commit with your edit.

## Running the notebook

Run the cells from top to bottom with Shift+Enter. Each code cell has a text cell above it that says what it does, how long it takes and what to do if it fails.

1. Setup: the four setup cells check the GPU, mount Drive, install the project and load your secrets. Colab asks for Drive access in a pop-up; accept it.
2. `## Detection`: downloads the dataset and trains the detector. Expect several hours.
3. `## Pitch keypoints`: the same for the pitch model.
4. `## Evaluate & publish`: scores both models and uploads them.

Run the two trainings in separate sessions if you can. Each section repeats its own setup cells, so a fresh runtime can start at any section. One training per session keeps you well inside the free-tier limits.

Everything that matters is saved on Google Drive under `MyDrive/futbol-eye`: `runs/` for checkpoints and weights, `datasets/` for the downloaded data and `publish/` for the folders that go to the Hub. Make sure your Drive has a few gigabytes free.

## After a disconnect

Colab disconnects idle or long sessions, and sometimes without warning. Nothing is lost. Reconnect, then run the same section again from its first cell. The training command finds the last checkpoint on Drive and resumes, and it continues the same W&B run. If the training had already finished, it prints the existing weights and stops.

Do not change the paths between attempts. A resume reads the dataset from the exact path used by the first run, which is why the dataset is stored on Drive too.

## Free-tier limits

Colab's free tier gives no guarantee. A T4 is usually available but not always, a session lasts at most roughly 12 hours and usually less, idle sessions are cut, and heavy use leads to a temporary cool-down of up to a day or more before you get a GPU again. If you hit the usage limit, wait and resume later; the checkpoints on Drive make that safe. Keep the browser tab open while training runs, and check on it now and then.

## Evaluate and publish

In `## Evaluate & publish`, paste the URL of each W&B run into the two `WANDB_URL_*` variables first. Open the run in W&B and copy the address from the browser.

The publish cells ask you to type `y` before anything is uploaded, once per model. The command writes the model card into the publish folder, then uploads. This is on purpose, so you confirm each upload yourself.

## Where to find the results

When a publish finishes, the cell prints `Published: <commit sha>`. Copy it.

- The Hugging Face repo is at `https://huggingface.co/<hf_repo>`, for example `https://huggingface.co/<your-username>/detector`.
- The commit SHA is also on the repo's page: click "Files and versions", then the commit history. The same SHA appears there.
- The training curves are in your W&B project `futbol-eye`.

## What to send back

Send these five items:

1. The detector repo ID, for example `<your-username>/detector`.
2. The detector commit SHA.
3. The pitch repo ID, for example `<your-username>/pitch-keypoints`.
4. The pitch commit SHA.
5. The W&B project or run URL.

## If something goes wrong

- `SecretNotFoundError` or "X is not set": the secret name has a typo or "Notebook access" is off. Fix it in the Secrets panel and run the environment cell again.
- "Remote branch train-v1 not found": the tag does not exist yet. Ask the maintainer to create it.
- Out of memory during training: restart the runtime (Runtime, then Restart session) and run the section again. It resumes.
- Roboflow download errors: check that the key is the private API key and that you are online, then run the cell again.

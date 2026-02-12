Perfect 👌 Let’s set this up **cleanly from scratch** and remove everything unnecessary.

We will end with:

* ✅ One Git repo → GitHub
* ✅ One DVC repo → inside the project
* ✅ One DVC remote storage → local folder
* ❌ No extra git repos
* ❌ No cross-repo confusion

---

# 🧹 STEP 0 — Clean Everything First

### 1️⃣ Delete the extra local Git repo (if it exists)

```bash
rm -rf /home/ubuntu/Projects/dvc/dvc_git
```

---

### 2️⃣ Go to your ML project

```bash
cd /home/ubuntu/Projects/multimodal-biometrics-mlops
```

Confirm:

```bash
pwd
```

Should print:

```
/home/ubuntu/Projects/multimodal-biometrics-mlops
```

---

### 3️⃣ Remove old DVC setup (clean reset)

```bash
rm -rf .dvc
rm -f .dvcignore
```

Commit cleanup:

```bash
git add .
git commit -m "Clean old DVC setup"
```

---

# 🚀 STEP 1 — Ensure Git is Correct

Check Git remote:

```bash
git remote -v
```

You should see:

```
origin  https://github.com/AmardeepRM/multimodal-biometrics-mlops.git
```

If not, add it:

```bash
git remote add origin https://github.com/AmardeepRM/multimodal-biometrics-mlops.git
```

---

# 🚀 STEP 2 — Initialize DVC (Inside Same Repo)

```bash
dvc init
```

Commit DVC files:

```bash
git add .dvc .dvcignore
git commit -m "Initialize DVC"
```

Now your repo has:

```
.git
.dvc
```

---

# 🚀 STEP 3 — Create Local DVC Storage Folder

Outside repo is OK for storage:

```bash
mkdir -p /home/ubuntu/Projects/dvc/dvc_db
```

⚠️ This folder is NOT a Git repo.
It is just storage.

---

# 🚀 STEP 4 — Connect DVC to Storage

Inside your ML repo:

```bash
dvc remote add -d dvc_db /home/ubuntu/Projects/dvc/dvc_db
```

Verify:

```bash
dvc remote list
```

You should see:

```
dvc_db  /home/ubuntu/Projects/dvc/dvc_db (default)
```

Commit this change:

```bash
git add .dvc/config
git commit -m "Configure local DVC storage"
```

---

# 🚀 STEP 5 — Create Clean Project Structure

Inside your repo:

```bash
mkdir -p data temp models
```

Commit folders:

```bash
touch data/.gitkeep temp/.gitkeep models/.gitkeep
git add .
git commit -m "Create project structure"
```

Now structure is:

```
Projects/
└── multimodal-biometrics-mlops/
      ├── .git
      ├── .dvc
      ├── data/
      ├── temp/
      └── models/
```

---

# 🚀 STEP 6 — Test DVC

Example:

```bash
echo "test" > data/sample.txt
dvc add data
git add data.dvc .gitignore
git commit -m "Track data with DVC"
dvc push
```

Check storage:

```bash
ls /home/ubuntu/Projects/dvc/dvc_db
```

You should see hashed DVC files.

---

# 🎯 FINAL STATE

## Git

```
origin → GitHub
```

## DVC

```
dvc_db → /home/ubuntu/Projects/dvc/dvc_db
```

## Clean Architecture

* One Git repo
* One DVC repo
* Local storage for data
* No extra git remotes
* No cross-folder tracking
* Prefect-safe
* Production-ready

---

# 🧠 Golden Rules From Now On

✔ Always run DVC inside `multimodal-biometrics-mlops`
✔ Only version data inside this folder
✔ Never `dvc add` absolute paths outside repo
✔ DVC storage can live anywhere

---

If you want next:

* 🔥 Production version using S3
* 🔥 Best folder layout for MLOps pipelines
* 🔥 Prefect + DVC integration best practices

Tell me 🚀

# Uploading this project to GitHub (beginner guide)
(This file is for you; delete it from the repo if you like.)

## Option A: in the browser, no installs
1. Go to https://github.com/Armin-sp/Analysing_Traffic_Congestion_using_ML_Algorithms
   (rename later: Settings > Repository name > `traffic-congestion-prediction`).
2. Click **Add file > Upload files**.
3. Unzip this project on your computer. Open the unzipped folder and drag **everything inside it** (README.md, src, reports, data, requirements.txt, .gitignore) into the browser window. Folders upload with their contents.
4. In "Commit changes" write: `Add traffic congestion ML pipeline` and click **Commit changes**.
Limit: 100 files per upload, 25 MB per file. This project is far below that.

## Option B: with git (the way you will use long term)
1. Install git: https://git-scm.com/downloads
2. Open a terminal in the unzipped project folder and run (once):
```
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```
3. Connect and upload:
```
git init
git add .
git commit -m "Add traffic congestion ML pipeline"
git branch -M main
git remote add origin https://github.com/Armin-sp/Analysing_Traffic_Congestion_using_ML_Algorithms.git
git pull origin main --allow-unrelated-histories
git push -u origin main
```
GitHub asks you to sign in on the first push (use the browser sign-in window, or a personal access token as the password).
4. Later, after any change: `git add .`  then  `git commit -m "what you changed"`  then  `git push`.

## After uploading
- Open the repo page and check that README.md displays with its images.
- Click the gear next to "About": add a description and topics (`machine-learning`, `traffic`, `xgboost`, `scikit-learn`).
- Pin it on your profile: your profile page > Customize your pins.

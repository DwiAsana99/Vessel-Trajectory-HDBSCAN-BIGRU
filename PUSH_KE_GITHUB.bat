@echo off
rem Jalankan di folder repo_github. Pastikan login Git di PC ini adalah akun DwiAsana99.
git init -b main 2>nul
git config user.name "DwiAsana99"
git config user.email "DwiAsana99@users.noreply.github.com"
git remote remove origin 2>nul
git remote add origin https://github.com/DwiAsana99/Vessel-Trajectory-HDBSCAN-BIGRU.git
git fetch origin
git checkout -B main origin/main
git add -A
git commit -m "Add code, configurations, data and results for the IASC manuscript"
git push origin main
pause

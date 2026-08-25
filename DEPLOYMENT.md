# Deploying to AWS EC2

This guide sets up the AI Learning Assistant on an EC2 instance with a `systemd`
service, so it survives terminal disconnects AND auto-restarts on reboot (better
than `nohup`/`screen` for anything semi-permanent).

## 1. Launch the instance

- **AMI**: Ubuntu 22.04 LTS
- **Instance type**: `t3.medium` recommended (2 vCPU / 4GB RAM). `t2.micro`/`t3.micro`
  (free tier) can work but sentence-transformers + chromadb + streamlit together are
  memory-hungry; expect it to be slow or occasionally OOM on 1GB RAM.
- **Storage**: default 8GB gp3 is fine for this project.
- **Security Group**: add an inbound rule —
  - Type: Custom TCP, Port: `8501`, Source: your IP (safer) or `0.0.0.0/0` (public,
    only if you don't mind anyone hitting the app — there's no auth built in).
  - Keep the default SSH (port 22) rule too.

## 2. Connect and install dependencies

```bash
ssh -i your-key.pem ubuntu@<EC2-PUBLIC-IP>

sudo apt update
sudo apt install python3-pip python3-venv unzip -y
```

## 3. Get the project onto the instance

Either `scp` the zip from your local machine:
```bash
# run this on your LOCAL machine, not on EC2
scp -i your-key.pem ai_learning_assistant.zip ubuntu@<EC2-PUBLIC-IP>:~
```
then on EC2:
```bash
unzip ai_learning_assistant.zip
cd ai_learning_assistant
```

Or, if you push the project to a GitHub repo, just `git clone` it instead.

## 4. Set up the Python environment

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Linux gets pre-built wheels for numpy/chromadb/etc, so this should install cleanly
without the compiler issues you hit on Windows.

## 5. Add your API key

```bash
cp .env.example .env
nano .env   # paste your GROQ_API_KEY, then Ctrl+O, Enter, Ctrl+X to save & exit
```

## 6. Quick manual test (before setting up the service)

```bash
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```
Visit `http://<EC2-PUBLIC-IP>:8501` in your browser. If it loads, Ctrl+C to stop it,
then move on to setting it up as a proper service.

## 7. Set up systemd for auto-restart + persistence

Create a service file:
```bash
sudo nano /etc/systemd/system/learning-assistant.service
```

Paste this in (adjust the paths if your username or folder name differs):

```ini
[Unit]
Description=AI Learning Assistant (Streamlit)
After=network.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/home/ubuntu/ai_learning_assistant
ExecStart=/home/ubuntu/ai_learning_assistant/venv/bin/streamlit run app.py --server.port 8501 --server.address 0.0.0.0
Restart=on-failure
RestartSec=5
EnvironmentFile=/home/ubuntu/ai_learning_assistant/.env

[Install]
WantedBy=multi-user.target
```

Save and exit (Ctrl+O, Enter, Ctrl+X), then:

```bash
sudo systemctl daemon-reload
sudo systemctl enable learning-assistant
sudo systemctl start learning-assistant
```

## 8. Verify it's running

```bash
sudo systemctl status learning-assistant
```
Should show `active (running)`. Visit `http://<EC2-PUBLIC-IP>:8501` again.

Useful commands going forward:
```bash
sudo systemctl restart learning-assistant   # after code changes
sudo systemctl stop learning-assistant
journalctl -u learning-assistant -f          # live logs (great for debugging)
```

Now even if you close your SSH session, reboot the instance, or the app crashes,
systemd keeps it running / restarts it automatically.

## 9. (Optional) Put it behind a domain + HTTPS

For a more "production" look on your resume/portfolio: point a domain at the EC2
IP and put nginx in front as a reverse proxy with a free Let's Encrypt/Certbot
certificate. Happy to walk through this if you want to go that far — but it's
optional polish, not required for the core project to work.

## Notes for interviews

- `systemd` with `Restart=on-failure` demonstrates you understand basic production
  reliability (process supervision), not just "it runs on my machine."
- `chroma_db/` persists on the EC2 instance's EBS volume across app restarts, but
  will be lost if you terminate (not just stop) the instance — mention this
  trade-off if asked about data durability, and the fix (EBS snapshot / S3 backup)
  if pushed further.

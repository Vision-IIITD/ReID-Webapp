
#  Webapp Setup Instructions

## Repository Setup

To clone the repository and switch to the correct branch, run:

```
git clone <command>
git checkout reid-testing
````

---

##  Modes of Operation

The webapp can be run in **two main modes**:

---

### 1. ReID Only Mode

To run the webapp in **ReID Only Mode**, make the following changes:

* In the `backend/.env` file:

  * Ensure that the feature flags on **lines 49–52** are **uncommented**.
  * Comment out the feature flags on **lines 43–46**.

* In the `frontend/.env.development` file:

  * Ensure that the feature flags for **ReID Only Mode** on **lines 35–39** are **uncommented**.
  * Comment out the feature flags for **Full Webapp Mode** on **lines 28–32**.

---

### 2. Full Webapp Mode

To run the webapp in **Full Webapp Mode**, make the following changes:

* In the `backend/.env` file:

  * Ensure that the feature flags on **lines 43–46** are **uncommented**.
  * Comment out the feature flags on **lines 49–52**.

* In the `frontend/.env.development` file:

  * Ensure that the feature flags for **Full Webapp Mode** on **lines 28–32** are **uncommented**.
  * Comment out the feature flags for **ReID Only Mode** on **lines 35–39**.

---

You can either use the **latest Docker images** or **set up the webapp locally**.

---

##  Local Setup Instructions

### 1. Changes in `frontend/.env.development`

* Ensure that the `REACT_APP_API_BASE_URL` (line 10) and the corresponding `PORT` are **uncommented** and configured correctly. And lines 14, and 15 are commented out.
* Edit the `REACT_APP_CAPTCHA_SITE_KEY` (line 20) since you'll be using your own.

### 2. Changes in `backend/.env`

* Ensure that the correct `DB_HOST` is **uncommented** (line 12), and the one above it(line 9) is **commented out**.
* Ensure that the actual `DB_PORT`, `DB_PASSWORD`, and `DB_NAME` are assigned according to your machine.
* Ensure that the correct `DB_URL` for **Local** is **uncommented** (line 24), and the one for **Docker** is **commented out** (line 21).
* Edit the `RECAPTCHA_SECRET_KEY` (line 30) since you'll be using your own.

  > **Note:** The secret and site keys are taken from the same API key pair generated via the [Google reCAPTCHA platform](https://www.google.com/recaptcha/admin/).
* Edit the file storage paths (lines 35 and 36) to your own paths accordingly.
* **Admin account auto-creation:**

  * If you need an admin account to be created automatically, ensure that **line 56** is set to `true`, with the credentials specified below.
  * If you do **not** want an admin account to be created automatically, comment out **lines 56–58**.
  (But ensure that then you're not toggling ReID only mode then, as there is no Guest signup option present in that mode.)

## Setting up the database

```bash
docker compose up -d db          # starts only the db service; backend/frontend services are not touched
docker compose logs db --tail 5  # to check the logs and whether the service has started or not
```


---
### 3. Additional Dependencies Installation

* Create a conda environment (if not already done), and install the dependencies/packages using the commands below:-

```bash
conda create -y -n webapp python=3.10.16 
pip install -r latest_virtenv_requirements.txt
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 -f https://download.pytorch.org/whl/cu118 
pip install -e wildlife-tools/
pip install pytorchwildlife==1.2.3

```

---
### 4. Model Weights installation

```bash
mkdir -p BirdCount/model_files/pth ObjectDetection/models/YOLO/runs/train/wii_28_072/weights 
gdown 1MiVNz53icmq-Miyn2ML3w0EELx1WDqHi -O BirdCount/model_files/pth/original.pth 
gdown 1jtUWahpwsVpe2QuLxC60z6pPBoZd7KgT -O ObjectDetection/models/YOLO/runs/train/wii_28_072/weights/best.pt 
gdown 1v6GjHgQtpGLUnchG0KUaTBUYGx4PQ1Rk -O ObjectDetection/models/YOLO/runs/train/wii_28_072/weights/bestx.pt

```
---
### 5. Running The Application

In one terminal window, inside the /backend directory run the command
```bash
uvicorn main:app --reload --host 192.168.<your>.<ip> --port 8000
```
In another terminal window, inside /frontend directory run the command
```bash
npm install
npm start
```
Finally, you can access the application at the links given at the end of this document.
---


## Docker Setup Instructions

### Pull the Docker Images

```bash
docker pull adminvision/frontend:latest
docker pull adminvision/backend:latest
```

### 1. Changes in `frontend/.env.development`

* Ensure that the `REACT_APP_API_BASE_URL` (line 14) and corresponding `WDS_SOCKET_PORT` (line 15) are **uncommented** and configured correctly.
* Edit the `REACT_APP_CAPTCHA_SITE_KEY` (line 20) since you'll be using your own.

### 2. Changes in `backend/.env`

* Ensure that the correct `DB_HOST` is **uncommented** (line 9), and the one below it (line 12) is **commented out**.
* Ensure that the correct `DB_URL` for **Docker** is **uncommented** (line 21), and the one for **Local deployment** is **commented out** (line 24).
* Edit the `RECAPTCHA_SECRET_KEY` (line 30) since you'll be using your own.

  > **Note:** The secret and site keys are taken from the same API key pair generated via the [Google reCAPTCHA platform](https://www.google.com/recaptcha/admin/).
* Edit the file storage paths (lines 35 and 36) to your own paths accordingly.
* **Admin account auto-creation:**

  * If you want an admin account to be created automatically, ensure that **line 56** is set to `true`, with credentials specified below.
  * If you do **not** want this, comment out **lines 56-58**.
  (But ensure that then you're not toggling ReID only mode then, as there is no Guest signup option present in that mode.)
#### Checking Logs

To view logs for the backend or frontend:

```bash
docker logs -f <name_of_container>
```

(Replace `<name_of_container>` with `backend` or `frontend`.)

#### Connecting to the Database

1. Ensure that the `db` container is running:

   ```bash
   docker ps -a
   ```

2. Enter the database container shell:

   ```bash
   docker exec -it <container_id> bash
   ```
   where the <container_id> can be noted by running the command mentioned above (in point 1.)

3. Once inside, connect to PostgreSQL:

   ```bash
   psql -U postgres
   \c <name_of_your_database>
   ```
   where <name_of_your_database> can be checked from the docker-compose.yml file 

You can now interact with the database as required.

---

### 3. Changes in `docker-compose.yml` (**AVOID IF ALREADY PULLED THE IMAGES**)

* To **build your own backend and frontend Docker images** (if you don't want to pull the images from dockerhub):

  * Uncomment **line 4** (backend build section).
  * Comment out the `adminvision/backend` image line.
  * In the frontend section, uncomment **line 28**, and comment out the corresponding `adminvision/frontend` image line.
* Ensure that the `REACT_APP_BASE_URL` is **uncommented** and edited according to your IP address.

---

### 4. Running the Containers

Pull the images (if not already done):

```bash
docker pull adminvision/backend:latest
docker pull adminvision/frontend:latest
```

Then start the containers:

```bash
docker compose up -d
```

---

## Accessing the Application

Once setup is complete (either locally or via Docker), you can access the webapp at:

* **Frontend:** `http://192.168.<your>.<ip>:<port_you_mentioned_in_.env.development>`
* **Backend:** `http://192.168.<your>.<ip>:<port_you_mentioned_in_.env>`





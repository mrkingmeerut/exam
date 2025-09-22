# ai-engine/Dockerfile
FROM python:3.9-slim

WORKDIR /usr/src/app

# Install system dependencies required by OpenCV
RUN apt-get update && apt-get install -y libgl1

COPY requirements.txt ./
# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 5001

# Use gunicorn for production
# It will look for the 'app' object in the 'proctoring.emotionDetector' module
CMD ["gunicorn", "--bind", "0.0.0.0:5001", "proctoring.emotionDetector:app"]

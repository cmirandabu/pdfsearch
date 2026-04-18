#!/usr/bin/env python
import os
import subprocess
import sys

# Set environment variables
os.environ['QDRANT_URL'] = 'https://dfcf8f6b-98ce-4945-8a35-5fdad81e14c3.us-east-1-1.aws.cloud.qdrant.io'
os.environ['QDRANT_API_KEY'] = 'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6ZjUxZmYzYjAtODJkNi00MWI3LTk3ZDYtZDM5YWVjZjYyYjJiIn0.kRr9aTcVyoOQXKciE2RZ_9UiGdA_z7XT_5BSuNHNVdw'
os.environ['PDF_FOLDER'] = r'C:\Users\cmiranda\AppProjects\pdfdata'

# Run uvicorn
subprocess.run([sys.executable, '-m', 'uvicorn', 'main:app', '--host', '0.0.0.0', '--port', '8000'])

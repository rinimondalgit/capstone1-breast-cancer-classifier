FROM public.ecr.aws/lambda/python:3.12

WORKDIR /var/task

COPY requirements.txt .
RUN pip install -r requirements.txt --no-cache-dir

# App + model artifacts
COPY lambda_function.py .
COPY models/ ./models/

CMD ["lambda_function.lambda_handler"]

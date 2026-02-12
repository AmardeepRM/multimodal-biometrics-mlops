import boto3

s3 = boto3.client("s3")

bucket_name = "my-mlops-bucket-123"

s3.download_file(bucket_name, "uploaded_test.txt", "downloaded.txt")

print("File downloaded successfully!")

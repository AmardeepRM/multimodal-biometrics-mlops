import os
import boto3
import hydra
from omegaconf import DictConfig

s3 = boto3.client("s3")

@hydra.main(config_path="../configs", config_name="config", version_base=None)
def upload_directory_to_s3(cfg: DictConfig) -> None:

    # print("Loaded config:", cfg)   

    uploaded_files = 0

    for root, dirs, files in os.walk(cfg.data.raw_dir):
        for filename in files:
            local_path = os.path.join(root, filename)

            relative_path = os.path.relpath(local_path, cfg.data.raw_dir)
            s3_key = os.path.join(cfg.data.s3_prefix, relative_path)

            print(f"Uploading: {local_path}  -->  s3://{cfg.data.bucket_name}/{s3_key}")

            s3.upload_file(local_path, cfg.data.bucket_name, s3_key)
            uploaded_files += 1

    print(f"\n Upload complete! Total files uploaded: {uploaded_files}")

if __name__ == "__main__":
    upload_directory_to_s3()

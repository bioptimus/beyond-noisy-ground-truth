"""Deploy a fresh M-Optimus SageMaker endpoint.

Usage:
    python deploy_endpoint.py

Prompts interactively (via Python's built-in input, so no shell interactions).
"""
import getpass
import os
import time

import boto3
import sagemaker
from sagemaker import ModelPackage

os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
role = input("SageMaker execution role ARN: ").strip()
arn  = input("M-Optimus model package ARN: ").strip()
assert role.startswith("arn:aws:iam::"), "role ARN must start with arn:aws:iam::"
assert arn.startswith("arn:aws:sagemaker:"), "model package ARN must start with arn:aws:sagemaker:"

sess = sagemaker.Session(boto_session=boto3.Session())
name = "m-optimus-paper-" + time.strftime("%Y-%m-%d-%H-%M-%S")
print(f"\nDeploying to {name} on ml.g5.xlarge (wait 5-8 min)...")
mp = ModelPackage(role=role, model_package_arn=arn, sagemaker_session=sess)
mp.deploy(
    initial_instance_count=1,
    instance_type="ml.g5.xlarge",
    endpoint_name=name,
    inference_ami_version="al2-ami-sagemaker-inference-gpu-3-1",
)
print(f"\nREADY: endpoint_name = {name}")

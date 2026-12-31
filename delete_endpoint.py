"""Delete every m-optimus-paper-* SageMaker endpoint (stops billing)."""
import sys, boto3
region = sys.argv[1] if len(sys.argv) > 1 else "us-east-1"
c = boto3.client("sagemaker", region_name=region)
eps = [e["EndpointName"] for e in c.list_endpoints()["Endpoints"] if e["EndpointName"].startswith("m-optimus-paper")]
if not eps: print("no m-optimus-paper endpoints found")
for n in eps:
    c.delete_endpoint(EndpointName=n); print("deleted", n)

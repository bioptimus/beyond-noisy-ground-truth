# Copyright 2026 Bioptimus
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Delete every m-optimus-paper-* SageMaker endpoint (stops billing)."""

import sys, boto3

region = sys.argv[1] if len(sys.argv) > 1 else "us-east-1"
c = boto3.client("sagemaker", region_name=region)
eps = [
    e["EndpointName"]
    for e in c.list_endpoints()["Endpoints"]
    if e["EndpointName"].startswith("m-optimus-paper")
]
if not eps:
    print("no m-optimus-paper endpoints found")
for n in eps:
    c.delete_endpoint(EndpointName=n)
    print("deleted", n)

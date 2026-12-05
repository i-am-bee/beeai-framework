# Deploy a BeeAI A2A Agent on Kubernetes

Container image and Kubernetes manifests (`ConfigMap`, `Secret`, `Deployment`, `Service`) for running a Python `RequirementAgent` over `A2AServer`.

See the [Deploy on Kubernetes guide](../../../../docs/src/content/docs/guides/kubernetes-deployment.mdx) for walkthrough steps, Ollama configuration, and production considerations.

```sh
# 1. Build the container image (push to your registry or load into kind/minikube)
docker build -t beeai-agent:latest .

# 2. Create the provider API key Secret (do not apply secret.yaml over it)
kubectl create secret generic beeai-agent-secret \
  --from-literal=OPENAI_API_KEY="$OPENAI_API_KEY"

# 3. Deploy to the cluster
kubectl apply -f configmap.yaml -f deployment.yaml -f service.yaml
```

#!/usr/bin/env bash
# Online Boutique + Linkerd (with viz) + Chaos Mesh. Needs kubectl, helm and the
# linkerd CLI (https://linkerd.io/2/getting-started/ ; edge release).
set -euo pipefail
NS=${NS:-boutique}
OB_VERSION=${OB_VERSION:-v0.10.7}
kubectl create namespace "$NS" --dry-run=client -o yaml | kubectl apply -f -

# Linkerd control plane and viz (its Prometheus is what the backend queries).
linkerd check --pre
linkerd install --crds | kubectl apply -f -
linkerd install | kubectl apply -f -
linkerd check
linkerd viz install | kubectl apply -f -
linkerd viz check

# Online Boutique with the Linkerd proxy injected into every pod.
kubectl annotate namespace "$NS" linkerd.io/inject=enabled --overwrite
kubectl -n "$NS" apply -f "https://raw.githubusercontent.com/GoogleCloudPlatform/microservices-demo/${OB_VERSION}/release/kubernetes-manifests.yaml"
kubectl -n "$NS" rollout status deployment/frontend --timeout=10m

# Chaos Mesh on containerd (GKE's runtime).
helm repo add chaos-mesh https://charts.chaos-mesh.org
helm repo update
helm upgrade --install chaos-mesh chaos-mesh/chaos-mesh -n chaos-mesh --create-namespace \
  --set chaosDaemon.runtime=containerd \
  --set chaosDaemon.socketPath=/run/containerd/containerd.sock
kubectl -n chaos-mesh rollout status deployment/chaos-controller-manager --timeout=10m
echo "Installed. Next: cluster/port-forward.sh"

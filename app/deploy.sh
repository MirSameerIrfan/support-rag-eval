#!/bin/bash
# Puts the chat demo online on Cloud Run. Safe to run again: each step skips what already exists, and a rerun
# deploys a new revision of the same service.
#
# Private unless DEMO_PUBLIC=yes. Private means only accounts allowed to invoke it, such as the project's owner, can
# open it, at localhost through `gcloud run services proxy` (printed at the end). A private deploy closes a public one.
#
# Costs: each new answer is real money (about $0.03), capped by DEMO_DAILY_USD ($1) and DEMO_TOTAL_USD ($10).
# Cloud Run, Cloud Build and Artifact Registry are billed to the project.
set -euo pipefail

PROJECT=support-rag-eval
REGION=us-central1
SERVICE=support-rag-demo
BUCKET=support-rag-eval-demo   # holds only the spend file
RUNTIME_SA="support-rag-demo@$PROJECT.iam.gserviceaccount.com"
BUILD_SA="support-rag-build@$PROJECT.iam.gserviceaccount.com"
ARMOR=support-rag-demo   # the Model Armor template: Google's prompt injection filter
OTLP=https://otlp-gateway-prod-ca-east-0.grafana.net/otlp

cd "$(dirname "$0")/.."

if [ "${DEMO_PUBLIC:-no}" = yes ]; then ACCESS=--allow-unauthenticated; else ACCESS=--no-allow-unauthenticated; fi

gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  modelarmor.googleapis.com --project "$PROJECT"

# Two service accounts, each with only what it needs: one builds the image, one runs the demo.
for name in support-rag-demo support-rag-build; do
  gcloud iam service-accounts describe "$name@$PROJECT.iam.gserviceaccount.com" --project "$PROJECT" >/dev/null 2>&1 ||
    gcloud iam service-accounts create "$name" --project "$PROJECT" --display-name "$name"
done
gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$BUILD_SA" --role roles/run.builder \
  --condition None >/dev/null
gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$RUNTIME_SA" --role roles/aiplatform.user \
  --condition None >/dev/null
gcloud secrets add-iam-policy-binding grafana-otlp-auth --project "$PROJECT" --member "serviceAccount:$RUNTIME_SA" \
  --role roles/secretmanager.secretAccessor >/dev/null

# A private bucket for the spend file, so the caps survive Cloud Run scaling to zero.
gcloud storage buckets describe "gs://$BUCKET" --project "$PROJECT" >/dev/null 2>&1 ||
  gcloud storage buckets create "gs://$BUCKET" --project "$PROJECT" --location "$REGION" \
    --uniform-bucket-level-access --public-access-prevention
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member "serviceAccount:$RUNTIME_SA" \
  --role roles/storage.objectUser >/dev/null

# Google's prompt injection filter, which the safety check runs beside our own policy (eval/safety.py). It's free up to
# 2 million tokens a month. Templates are regional, so gcloud has to be pointed at the region's address.
export CLOUDSDK_API_ENDPOINT_OVERRIDES_MODELARMOR="https://modelarmor.$REGION.rep.googleapis.com/"
gcloud model-armor templates describe "$ARMOR" --location "$REGION" --project "$PROJECT" >/dev/null 2>&1 ||
  gcloud model-armor templates create "$ARMOR" --location "$REGION" --project "$PROJECT" \
    --pi-and-jailbreak-filter-settings-enforcement=enabled \
    --pi-and-jailbreak-filter-settings-confidence-level=medium-and-above
gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$RUNTIME_SA" --role roles/modelarmor.user \
  --condition None >/dev/null

gcloud artifacts repositories describe cloud-run-source-deploy --location "$REGION" --project "$PROJECT" >/dev/null 2>&1 ||
  gcloud artifacts repositories create cloud-run-source-deploy --repository-format docker --location "$REGION" \
    --project "$PROJECT"

# One instance at most, because the visitor counts live in memory. CPU stays on between requests, so telemetry is sent
# as it happens rather than when the next visitor arrives. The 300-second timeout leaves room for Gemini's retries
# (up to 75 seconds of waiting per call) on top of the 60-second limit per call.
gcloud run deploy "$SERVICE" --source . --project "$PROJECT" --region "$REGION" \
  --build-service-account "projects/$PROJECT/serviceAccounts/$BUILD_SA" \
  --service-account "$RUNTIME_SA" \
  "$ACCESS" \
  --min-instances 0 --max-instances 1 --cpu 1 --memory 1Gi --no-cpu-throttling --cpu-boost --timeout 300 \
  --set-env-vars "DEMO_SPEND_FILE=gs://$BUCKET/spend.json,DEMO_MODEL_ARMOR=projects/$PROJECT/locations/$REGION/templates/$ARMOR,OTEL_EXPORTER_OTLP_ENDPOINT=$OTLP,OTEL_RESOURCE_ATTRIBUTES=deployment.environment.name=prod" \
  --set-secrets "GRAFANA_OTLP_AUTH=grafana-otlp-auth:latest" \
  --quiet

gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format "value(status.url)"
if [ "$ACCESS" = --no-allow-unauthenticated ]; then
  echo "Private. To open it: gcloud run services proxy $SERVICE --project $PROJECT --region $REGION --port 8080, then http://localhost:8080"
fi

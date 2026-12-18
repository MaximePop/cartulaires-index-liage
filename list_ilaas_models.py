"""List model ids available on the ILaaS endpoint.

Usage (ILAAS_API_KEY must be set in the environment):
  python list_ilaas_models.py
"""

import os
import sys

import requests

BASE_URL = "https://llm.ilaas.fr/v1"

key = os.environ.get("ILAAS_API_KEY", "").strip()
if not key:
    print("ILAAS_API_KEY manquante. Fais d'abord :  set ILAAS_API_KEY=ta_clé")
    sys.exit(1)

resp = requests.get(
    f"{BASE_URL}/models",
    headers={"Authorization": f"Bearer {key}"},
    timeout=30,
)
print(f"HTTP {resp.status_code}")
resp.raise_for_status()
models = resp.json().get("data", [])
if not models:
    print("Aucun modèle renvoyé. Réponse brute :")
    print(resp.text[:1000])
else:
    print(f"{len(models)} modèle(s) disponible(s) :")
    for m in models:
        print(f"  --model {m.get('id')}")

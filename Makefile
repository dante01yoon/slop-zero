.PHONY: install-proxy install-worker test mcp eval tf-init tf-plan tf-apply tf-destroy

install-proxy:
	uv sync --extra dev

install-worker:
	uv sync --extra worker --extra dev

test:
	uv run pytest -v

mcp:
	uv run slop-zero-mcp

eval:
	uv run slop-zero-eval

tf-init:
	terraform -chdir=infra/terraform init

tf-plan:
	terraform -chdir=infra/terraform plan

tf-apply:
	terraform -chdir=infra/terraform apply

tf-destroy:
	terraform -chdir=infra/terraform destroy

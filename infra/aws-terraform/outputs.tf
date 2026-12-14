output "instance_id" {
  value = aws_instance.worker.id
}

output "aws_region" {
  value = var.aws_region
}

output "local_env_snippet" {
  description = "Paste into your local .env for the lightweight MCP proxy"
  value       = <<-EOT
    COMPUTE_PROVIDER=aws
    AWS_INSTANCE_ID=${aws_instance.worker.id}
    AWS_REGION=${var.aws_region}
    WORKER_PORT=${var.worker_port}
  EOT
}

output "vm_name" {
  value = google_compute_instance.spot_worker.name
}

output "zone" {
  value = google_compute_instance.spot_worker.zone
}

output "project_id" {
  value = var.project_id
}

output "local_env_snippet" {
  description = "Paste into your local .env for the lightweight MCP proxy"
  value       = <<-EOT
    GCP_PROJECT_ID=${var.project_id}
    GCP_ZONE=${var.zone}
    GCP_VM_NAME=${google_compute_instance.spot_worker.name}
    WORKER_PORT=${var.worker_port}
  EOT
}

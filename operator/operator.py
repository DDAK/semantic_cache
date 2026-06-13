import kopf
import kubernetes.client as k8s
from kubernetes.client.rest import ApiException
import logging

@kopf.on.create('semantickv.io', 'v1alpha1', 'semantickvclusters')
def create_fn(spec, name, namespace, logger, **kwargs):
    size = spec.get('size', 3)
    embedding_provider = spec.get('embedding_provider', 'hash')
    embedding_model = spec.get('embedding_model', 'all-MiniLM-L6-v2')
    openai_api_key = spec.get('openai_api_key', None)
    image = spec.get('image', 'semantic-kv:latest')

    # Kubernetes API clients
    core_v1 = k8s.CoreV1Api()
    apps_v1 = k8s.AppsV1Api()

    headless_service_name = f"{name}-headless"

    # 1. Create Headless Service for StatefulSet
    svc = k8s.V1Service(
        metadata=k8s.V1ObjectMeta(
            name=headless_service_name,
            namespace=namespace,
        ),
        spec=k8s.V1ServiceSpec(
            cluster_ip="None", # Headless
            selector={"app": name},
            ports=[k8s.V1ServicePort(port=8815, name="grpc")]
        )
    )
    
    kopf.adopt(svc)
    try:
        core_v1.create_namespaced_service(namespace=namespace, body=svc)
        logger.info(f"Created Headless Service: {headless_service_name}")
    except ApiException as e:
        if e.status == 409:
            logger.info(f"Service {headless_service_name} already exists.")
        else:
            raise

    # 2. Create StatefulSet
    # Generate the startup script to dynamically find replicas
    startup_script = f"""
REPLICAS=""
for i in $(seq 0 $(({size} - 1))); do
    HOST="{name}-$i.{headless_service_name}.{namespace}.svc.cluster.local"
    # The hostname in a StatefulSet pod is the pod name
    if [ "$HOSTNAME" != "{name}-$i" ]; then
        if [ -n "$REPLICAS" ]; then
            REPLICAS="$REPLICAS grpc://$HOST:8815"
        else
            REPLICAS="grpc://$HOST:8815"
        fi
    fi
done

echo "Starting Semantic KV Node $HOSTNAME"
echo "Replicas: $REPLICAS"

exec python -m semantic_kv.node --host 0.0.0.0 --port 8815 --node-id $HOSTNAME \\
    --embedding-provider {embedding_provider} \\
    --embedding-model {embedding_model} \\
    --replica-nodes $REPLICAS
"""

    sts = k8s.V1StatefulSet(
        metadata=k8s.V1ObjectMeta(
            name=name,
            namespace=namespace,
        ),
        spec=k8s.V1StatefulSetSpec(
            service_name=headless_service_name,
            replicas=size,
            selector=k8s.V1LabelSelector(
                match_labels={"app": name}
            ),
            template=k8s.V1PodTemplateSpec(
                metadata=k8s.V1ObjectMeta(
                    labels={"app": name}
                ),
                spec=k8s.V1PodSpec(
                    containers=[
                        k8s.V1Container(
                            name="semantic-kv",
                            image=image,
                            image_pull_policy="IfNotPresent",
                            command=["/bin/sh", "-c"],
                            args=[startup_script],
                            env=[
                                k8s.V1EnvVar(name="OPENAI_API_KEY", value=openai_api_key)
                            ] if openai_api_key else [],
                            ports=[k8s.V1ContainerPort(container_port=8815)],
                            volume_mounts=[
                                k8s.V1VolumeMount(
                                    name="data",
                                    mount_path="/data"
                                )
                            ]
                        )
                    ]
                )
            ),
            volume_claim_templates=[
                k8s.V1PersistentVolumeClaim(
                    metadata=k8s.V1ObjectMeta(
                        name="data"
                    ),
                    spec=k8s.V1PersistentVolumeClaimSpec(
                        access_modes=["ReadWriteOnce"],
                        resources=k8s.V1ResourceRequirements(
                            requests={"storage": "1Gi"}
                        )
                    )
                )
            ]
        )
    )

    kopf.adopt(sts)
    try:
        apps_v1.create_namespaced_stateful_set(namespace=namespace, body=sts)
        logger.info(f"Created StatefulSet: {name}")
    except ApiException as e:
        if e.status == 409:
            logger.info(f"StatefulSet {name} already exists.")
        else:
            raise

    return {'message': f'Successfully created SemanticKVCluster {name} with size {size}'}

@kopf.on.update('semantickv.io', 'v1alpha1', 'semantickvclusters')
def update_fn(spec, name, namespace, logger, **kwargs):
    size = spec.get('size', 3)
    apps_v1 = k8s.AppsV1Api()
    
    try:
        sts = apps_v1.read_namespaced_stateful_set(name=name, namespace=namespace)
        if sts.spec.replicas != size:
            sts.spec.replicas = size
            apps_v1.patch_namespaced_stateful_set(name=name, namespace=namespace, body=sts)
            logger.info(f"Scaled StatefulSet {name} to {size} replicas")
    except ApiException as e:
        logger.error(f"Failed to update StatefulSet {name}: {e}")
        raise

#!/bin/bash
# Script to connect existing Franka container to SAM2 network

# ============================================================================
# Instructions for connecting Franka container to SAM2
# ============================================================================

echo "==========================================="
echo "SAM2 + Franka Docker Network Setup"
echo "==========================================="
echo ""

# Check if robot-network exists
if docker network ls | grep -q "robot-network"; then
    echo "[OK] robot-network already exists"
else
    echo "[INFO] Creating robot-network..."
    docker network create robot-network
fi

echo ""
echo "To connect your existing Franka container to SAM2:"
echo ""
echo "Option 1: Connect existing running container"
echo "-------------------------------------------"
echo "  docker network connect robot-network <franka_container_name>"
echo ""
echo "  Example:"
echo "  docker network connect robot-network franka-ros"
echo ""

echo "Option 2: Start Franka container with network"
echo "---------------------------------------------"
echo "  docker run --network robot-network ... <franka_image>"
echo ""

echo "Option 3: Add to Franka's docker-compose.yml"
echo "--------------------------------------------"
echo '  services:'
echo '    franka:'
echo '      # ... your existing config ...'
echo '      networks:'
echo '        - robot-network'
echo ''
echo '  networks:'
echo '    robot-network:'
echo '      external: true'
echo ""

echo "==========================================="
echo "Testing Connection"
echo "==========================================="
echo ""
echo "From inside Franka container, test connection:"
echo "  curl http://sam2-server:8000/health"
echo ""
echo "Or use Python:"
echo "  import requests"
echo "  response = requests.get('http://sam2-server:8000/health')"
echo "  print(response.json())"
echo ""

# List current containers on robot-network
echo "==========================================="
echo "Current containers on robot-network:"
echo "==========================================="
docker network inspect robot-network --format '{{range .Containers}}{{.Name}} {{end}}' 2>/dev/null || echo "Network not yet created"
echo ""

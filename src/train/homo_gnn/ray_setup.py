"""
Ray setup and initialization utilities.
"""

import subprocess
import time
from typing import Optional


def setup_ray_dashboard(args, tmp_dir: str) -> None:
    """Setup Ray with dashboard configuration."""
    import ray
    import requests
    
    try:
        # Check if Ray is already running
        try:
            ray.get_runtime_context()
            print("Ray is already running")
            # Check if dashboard is accessible
            try:
                response = requests.get("http://localhost:8265", timeout=2)
                print("Ray dashboard is accessible")
            except:
                print("Ray is running but dashboard may not be accessible")
        except:
            print("Starting Ray with explicit dashboard configuration...")
            if args.use_gpu: 
                ray.init(
                    _temp_dir=tmp_dir, 
                    num_gpus=1, 
                    num_cpus=3,  # Further reduced CPU usage for less parallelism
                    object_store_memory=1000000000,  # Reduced to 1GB object store to prevent OOM
                    dashboard_host="0.0.0.0",
                    dashboard_port=8265,
                    include_dashboard=True,
                    dashboard_oauth_token=None,
                    dashboard_oauth_redirect_uri=None
                )
            else:
                ray.init(
                    _temp_dir=tmp_dir, 
                    num_cpus=3,  # Further reduced CPU usage for less parallelism
                    num_gpus=0, 
                    object_store_memory=1000000000,  # Reduced to 1GB object store to prevent OOM
                    dashboard_host="0.0.0.0",
                    dashboard_port=8265,
                    include_dashboard=True,
                    dashboard_oauth_token=None,
                    dashboard_oauth_redirect_uri=None
                )
            print("Ray started successfully with dashboard")
            print(f"Dashboard available at: http://localhost:8265")
            
            # Wait a moment for dashboard to fully start
            time.sleep(2)
            
            # Verify dashboard is accessible
            try:
                response = requests.get("http://localhost:8265", timeout=5)
                print("Dashboard is accessible and responding")
            except Exception as e:
                print(f"WARNING: Dashboard may not be fully ready yet: {e}")
                print("Trying alternative Ray startup method...")
                
                # Try using ray start command as fallback
                try_ray_start_command(args)
                
    except Exception as e:
        print(f"WARNING: Fallback method also failed: {e}")
        print("You can still access it at http://localhost:8265")


def try_ray_start_command(args) -> None:
    """Try starting Ray using command line as fallback."""
    import ray
    
    try:
        # Shutdown current Ray if it exists
        try:
            ray.shutdown()
        except:
            pass
        
        # Start Ray using command line
        if args.use_gpu:
            cmd = ["ray", "start", "--head", "--dashboard-host=0.0.0.0", "--dashboard-port=8265", "--num-gpus=1"]
        else:
            cmd = ["ray", "start", "--head", "--dashboard-host=0.0.0.0", "--dashboard-port=8265"]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        
        if result.returncode == 0:
            print("Ray started successfully using ray start command")
            print("Dashboard available at: http://localhost:8265")
        else:
            print(f"WARNING: Ray start command failed: {result.stderr}")
            print("Continuing anyway - dashboard may still work")
            
    except Exception as fallback_error:
        print(f"WARNING: Fallback method also failed: {fallback_error}")
        print("You can still access it at http://localhost:8265")


def check_ray_installation() -> bool:
    """Check if Ray is properly installed."""
    try:
        import ray
        return True
    except ImportError:
        return False


def validate_ray_requirements() -> None:
    """Validate that Ray requirements are met."""
    if not check_ray_installation():
        raise RuntimeError("Ray is required for --use-ray but is not installed. Install with 'pip install ray[tune]'") 
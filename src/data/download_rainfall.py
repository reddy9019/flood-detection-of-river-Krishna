import os
import sys
import earthaccess
import argparse
from pathlib import Path

# Fix path for local imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

def main():
    parser = argparse.ArgumentParser(description="NASA GPM IMERG Rainfall Downloader")
    parser.add_argument("--username", help="Earthdata username")
    parser.add_argument("--password", help="Earthdata password")
    parser.add_argument("--url-file", help="Path to a text file containing URLs")
    parser.add_argument("--output-dir", default="data/raw/rainfall", help="Directory to save downloads")
    args = parser.parse_args()

    print("=== NASA GPM IMERG Rainfall Downloader (EarthAccess) ===")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Authenticate
    try:
        auth = earthaccess.login(strategy="interactive") # This will prompt if no .netrc
    except Exception as e:
        print(f"Authentication setup failed: {e}")
        return

    # 2. Get URLs
    urls = []
    if args.url_file and os.path.exists(args.url_file):
        with open(args.url_file, 'r') as f:
            urls = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    
    if not urls:
        print("No URLs found. Provide a url-file.")
        return

    print(f"\nAttempting to download {len(urls)} files...")
    
    # 3. Download
    try:
        # earthaccess can take a list of URLs directly
        # It handles auth automatically if login() was called
        downloaded_files = earthaccess.download(urls, local_path=str(output_dir))
        print(f"\nSummary: {len(downloaded_files)} files downloaded successfully.")
    except Exception as e:
        print(f"Download failed: {e}")

if __name__ == "__main__":
    main()

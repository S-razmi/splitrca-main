import os
import shutil
import sys

def copy_files():
    # Define root directories
    workspace_root = os.getcwd()
    data_root = os.path.join(workspace_root, 'data')
    processed_root = os.path.join(workspace_root, 'processed_data')

    # Files to copy
    # User requested: "metrics.csv", "trace.csv", "inject_time.txt"
    # Found in system: "traces.csv" (plural). adding that as fallback/primary.
    target_files = ['metrics.csv', 'trace.csv', 'traces.csv', 'inject_time.txt']

    print(f"Walking through {processed_root}...")

    # Traverse the processed_data directory
    for root, dirs, files in os.walk(processed_root):
        # Calculate relative path from processed_data
        rel_path = os.path.relpath(root, processed_root)
        
        if rel_path == '.':
            continue

        parts = rel_path.split(os.sep)
        
        # logic: processed_data/<GROUP>/<EXP>/... -> data/<EXP>/...
        # We need at least 2 parts (Group + Experiment) to map to data root structure
        # data root contains RE2-OB etc.
        # processed_data contains RE2/RE2-OB
        
        if len(parts) < 2:
            # e.g. processed_data/RE2 -> we don't expect files here or mapping is ambiguous/not needed based on observation
            continue
            
        # Skip the first part (the group folder like RE2, RE3)
        data_rel_parts = parts[1:]
        data_dir_rel = os.path.join(*data_rel_parts)
        data_dir_abs = os.path.join(data_root, data_dir_rel)

        # Check if this directory exists in data folder
        if os.path.isdir(data_dir_abs):
            # Check for files
            for filename in target_files:
                src_file = os.path.join(data_dir_abs, filename)
                dst_file = os.path.join(root, filename)
                
                if os.path.exists(src_file):
                    if os.path.exists(dst_file):
                        # Optional: Skip if already exists or overwrite?
                        # User didn't specify. Overwriting ensures it's the copy of data folder.
                        # But maybe check modification time? 
                        # I'll overwrite to be safe/correct as per "copies ... to ..."
                        pass
                    
                    try:
                        shutil.copy2(src_file, dst_file)
                        print(f"Copied: {src_file} -> {dst_file}")
                    except Exception as e:
                        print(f"Error copying {src_file}: {e}")
                else:
                    # If user asked for trace.csv and we found traces.csv, we handle it by having both in list
                    # So if trace.csv matches nothing, silent.
                    # If traces.csv matches, it copies.
                    pass

if __name__ == "__main__":
    copy_files()

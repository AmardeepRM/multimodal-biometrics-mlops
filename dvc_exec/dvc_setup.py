import subprocess
import yaml
from pathlib import Path
import shutil
import hydra
from omegaconf import DictConfig


@hydra.main(config_path="../configs", config_name="config.yaml", version_base=None)
def main(cfg: DictConfig):
    input_data = Path(cfg.dvc.dvc_track_folder_basepath)
    working_directory = input_data.parent

    class Initializer:
        def __init__(self, cfg, working_directory):
            self.cfg = cfg
            self.working_directory = working_directory

        def push(self, input_data):
            print("Starting DVC push operation...")
            commands = [
                ['dvc', 'add', str(input_data)],
                ['git', 'status'],
                ['dvc', 'push'],
                ['git', 'add', '--all'],
                ['git', 'commit', '-m', f'{self.cfg.dvc.commit_msg}'],
                ['git', 'push', '-u', 'origin', f'{self.cfg.dvc.branch}'],
                ['git', 'tag', f'{self.cfg.dvc.pushtag}'],
                ['git', 'push', '--tags'],
            ]
            self.run_commands(commands)

        def pull(self):
            print("Starting DVC pull operation...")
            commands = [
                ['git', 'checkout', self.cfg.dvc.pull_tag],
                ['dvc', 'pull'] if self.cfg.dvc.force != "yes" else ['dvc', 'pull', '--force']
            ]
            self.run_commands(commands)

            # Clean up: Delete .dvc directory and Git tag
            self.cleanup()
            print("DVC successfully registered and DVC request test successfully completed.")


        def dvc_initializer(self):
            print("Initializing DVC and Git repositories...")
            commands = [
                ['git', 'init'],
                ['dvc', 'init'],
                ['git', 'remote', 'add', 'origin', self.cfg.dvc.git_remote_path],
                ['dvc', 'remote', 'add', '-d', f'{self.cfg.dvc.dvc_database_name}', f'{self.cfg.dvc.dvc_remote_path}']
            ]
            self.run_commands(commands)

        def cleanup(self):
            # Delete the .dvc directory if it exists
            dvc_dir = self.working_directory / '.dvc'

            dvc_ignore = self.working_directory / '.dvcignore'

            if dvc_dir.exists()  and dvc_dir.is_dir():
                print(f"Deleting .dvc directory: {dvc_dir}")
                shutil.rmtree(dvc_dir)

            if dvc_ignore.exists() and dvc_ignore.is_file():
                print(f"Deleting .dvcignore file: {dvc_ignore}")
                dvc_ignore.unlink()

            # Remove the Git tag
            print(f"Removing Git tag: {self.cfg.dvc.pushtag}")
            self.run_command(['git', 'tag', '-d', self.cfg.dvc.pushtag])  # Delete local tag
            self.run_command(['git', 'push', '--delete', 'origin', self.cfg.dvc.pushtag])  # Delete remote tag


        def run_command(self, command):
            print(f"Running command: {' '.join(command)}")
            result = subprocess.run(
                command, 
                cwd=self.working_directory, 
                stdout=subprocess.PIPE, 
                stderr=subprocess.PIPE, 
                text=True,
                )
            if result.returncode != 0:
                print(f"Error executing command {' '.join(command)}: {result.stderr}")
            else:
                print(f"Command output: {result.stdout}")

        def run_commands(self, commands):
            for command in commands:
                self.run_command(command)

    initializer = Initializer(cfg, working_directory)
    initializer.dvc_initializer()


if __name__ == "__main__":
    main()



"""Version of ORB: name of the git branch and short hash of the commit, or
'unknown' if ORB is not run from a git repository.
"""

import os
import logging

__version__ = 'unknown'

try: import git
except ImportError:
    logging.debug('git import error: pip install gitpython')
else:
    # get git branch (if possible)
    repo_path = os.path.abspath(os.path.dirname(__file__) + os.sep + '..')
    try:
        repo = git.Repo(repo_path)
        try:
            branch_name = repo.active_branch.name
        except TypeError:
            # detached HEAD (checkout of a tag or of a commit): there
            # is no active branch
            branch_name = 'detached'
        __version__ = branch_name + '.' + repo.git.rev_parse(repo.head.object.hexsha, short=4)
    except (git.GitError, ValueError):
        pass

        

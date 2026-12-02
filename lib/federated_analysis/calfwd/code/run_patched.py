import sys, os, runpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import d014_patch
sys.argv = ['fwd_run.py'] + sys.argv[1:]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fwd_run.py'), run_name='__main__')

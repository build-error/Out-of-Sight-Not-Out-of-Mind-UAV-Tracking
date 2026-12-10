"""Where the code finds ORTrack, the datasets and the files shipped with this repository.

Every location can be changed with an environment variable, so nothing needs editing:

  ORTRACK_ROOT       clone of the official ORTrack repository (default: external/ORTrack)
  ORTRACK_CHECKPOINT ORTrack's DeiT-tiny checkpoint (default: inside the clone, where ORTrack's README puts it)
  DATA_ROOT          parent folder of the datasets below (default: datasets/)
  UAV123_ROOT        UAV123 with data_seq/UAV123/<folder>/000001.jpg, anno/UAV123/ and anno/UAV20L/
  UAVDT_ROOT         UAVDT single-object benchmark, sequences/<name>/img000001.jpg and anno/<name>_gt.txt
  DTB70_ROOT         DTB70, <name>/img/00001.jpg and <name>/groundtruth_rect.txt
  VISDRONE2018_ROOT  VisDrone2018-SOT test-dev, sequences/<name>/img0000001.jpg and annotations/<name>.txt
  VISDRONE_TRAIN     VisDrone2019-SOT training folders (with sequences/ and annotations/), separated by ':'
  VISDRONE_VAL       VisDrone2019-SOT-val folder (validation crops for choosing the head's epoch)
  LASOT_ROOT         LaSOT as downloaded: one <class>.zip per class
"""
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def _env(name, default):
    return os.path.expanduser(os.environ.get(name, default))


ORTRACK = _env('ORTRACK_ROOT', os.path.join(REPO, 'external', 'ORTrack'))
DATA_ROOT = _env('DATA_ROOT', os.path.join(REPO, 'datasets'))
UAV123 = _env('UAV123_ROOT', os.path.join(DATA_ROOT, 'UAV123'))
UAVDT = _env('UAVDT_ROOT', os.path.join(DATA_ROOT, 'UAVDT'))
DTB70 = _env('DTB70_ROOT', os.path.join(DATA_ROOT, 'DTB70'))
VISDRONE2018 = _env('VISDRONE2018_ROOT', os.path.join(DATA_ROOT, 'VisDrone2018-SOT-test-dev'))
VISDRONE_TRAIN = _env('VISDRONE_TRAIN', os.path.join(DATA_ROOT, 'VisDrone2019-SOT-train')).split(':')
VISDRONE_VAL = _env('VISDRONE_VAL', os.path.join(DATA_ROOT, 'VisDrone2019-SOT-val'))
LASOT = _env('LASOT_ROOT', os.path.join(DATA_ROOT, 'LaSOT'))

# shipped with the repository
CONFIGS = os.path.join(REPO, 'configs')
CHECKPOINTS = os.path.join(REPO, 'checkpoints')
DATA = os.path.join(REPO, 'data')
RESULTS = os.path.join(REPO, 'results')
BASELINE = os.path.join(RESULTS, 'baseline')      # plain ORTrack on every full sequence (inputs for the rest)
HOMOGRAPHIES = os.path.join(DATA, 'homographies')  # camera motion, per evaluation set and sequence


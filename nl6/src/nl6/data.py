"""Experiments read only the published files, checked by size and SHA-256: float64 GPU solves of chaotic systems change
with the hardware, the PyTorch and CUDA versions and the batch size, so running the recipe again does not reproduce the
benchmark's bytes."""

REPOSITORY = "danidss/TheNL6"
REVISION = "4c7a237306715e348628a94d56e0d3c04dde263a"
PARTS = ("train", "valid", "test", "checks/train_valid", "checks/test")
FILES = {
    "dno/train.h5": ("bdaf4864571d88fa2aff80e7992fea6577b5fb03702cce2f371ea55dc700b605", 49172192),
    "dno/valid.h5": ("fecff9106ad244df8d1792e549c6e5ec3d83a39538f67125c2d18c6433fcc947", 9841440),
    "dno/test.h5": ("84a995d19d84ca93a7a46309b8b9dd15efd8c3c0380af626f1d12b1c7f930094", 9841440),
    "dno/checks/train_valid.h5": ("71eadf638465d7f5f07dc57e7dbee59009e08f41cebfc5ac2463140031e21073", 3257057),
    "dno/checks/test.h5": ("bc07fecba529faed2ff619a77ad1b8a3491fd3776ec8ad55fb9f159baa3ee332", 3152893),
    "hyp/train.h5": ("dd65962d5dbf9a0dcb0892ac5607e203cd0eed50842f8a765408f0ddda5d9518", 262164192),
    "hyp/valid.h5": ("4d75d7afd6cbbee733e742b997952e7d2c936f18ff6e37410c56cd6a699a979e", 52439840),
    "hyp/test.h5": ("3734d31fe82e56edcf48068352f3d41e93b8a86fb6b559f5ce450023945452d8", 52439840),
    "hyp/checks/train_valid.h5": ("e757d6fca3d52dae2504ec329dd334a50b373aa55a04086776c885b0426498fe", 24568265),
    "hyp/checks/test.h5": ("daa1e2d7dc6775efa9db4ed5d3340d8098e09b0d139e9aa03bee033b8aacc4d4", 24477864),
    "ks/train.h5": ("577e5a6afb6caf5704e79a63917f72f7f1e89894420341c5febb3bf68f5ac70b", 327700192),
    "ks/valid.h5": ("cb9880d80372a53bc1f91ae358d6106d0714911907fbef7c6e5182d6a8d960b2", 65547040),
    "ks/test.h5": ("0bbd1a6823046cf6cd7572179106c706c45ec35234d12b9a4b6d22e6fb7ecd0e", 65547040),
    "ks/checks/train_valid.h5": ("d81aba6aae60f57e4ee87cdcc57d17dc96aad6a66c9bda3d8776b195c3ba0a73", 45957944),
    "ks/checks/test.h5": ("4fa105c2429691f9bb5e3eacc4751866ad5383daadc4ae879700e986f967924b", 45897483),
    "sqg/train.h5": ("53c197adedb555a11a40813aa3ab9282d48fad106f449e9353de3debaa6b9097", 327700192),
    "sqg/valid.h5": ("0448af96cf438524ee2182d068fff3990bbf008e5bb06efdd06c09731db9b5e2", 65547040),
    "sqg/test.h5": ("f2d34da01766d1d39031d00181adb6d4c35fbda6bb0090fc529c12b09b194b78", 65547040),
    "sqg/checks/train_valid.h5": ("1433754e5771c62ef7aff103571c6f7aee234385547425def4adb67f60a68818", 46079033),
    "sqg/checks/test.h5": ("1af9e42fb78ab83e1f952409c8a3d353248d8ebf324589c881f268e8ed005e2b", 46024549),
    "stf/train.h5": ("83f66a6365f762a4b815a2e9bdb7f05248ac8d343b3ac555fab21dd5cdd707dd", 655380192),
    "stf/valid.h5": ("27c9693e537a4bf3c668cce20133ab4282b881a1c9d36d9310ae4c4426722183", 131083040),
    "stf/test.h5": ("c607dbe5e55ab16fc91defc0b8a400799b666a24815b1859f918e612ac411157", 131083040),
    "stf/checks/train_valid.h5": ("aa0c9d128d199352fbc28a06762527dcfe385eb62200ab2106e2bbc016d60a55", 86053691),
    "stf/checks/test.h5": ("6e2bdca6e2240da7976c764582ffac1538fad845ad03d2952dd1b05267b87297", 85996899),
    "vaw/train.h5": ("0174bd425b716c09e032e1044691c30d9bd2b14454d75f5eb29124b212db63e9", 688148192),
    "vaw/valid.h5": ("277fbf37260e6c20378744d41c14fc0009a35a71363e0b048b8f4e18acac6544", 137636640),
    "vaw/test.h5": ("a6c35a968cc8b064919c39ee671efa51ab8cf2772e2b3cdfc9a8616be0f418ab", 137636640),
    "vaw/checks/train_valid.h5": ("11c60df4377df18e75edf1475be7bc1efc452aa32eca2b8753997efe006dea09", 85933036),
    "vaw/checks/test.h5": ("194c0cdfd6af66397424e39c482456b2ca023359a1018c7a6b95dd6286845875", 85856339),
}

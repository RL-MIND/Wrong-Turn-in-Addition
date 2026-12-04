import sys
from wrong_turn.__main__ import main


if __name__ == "__main__":
    sys.argv.insert(1, "correct")
    main()

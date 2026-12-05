"""Compatibility entry point for the MNIST training script."""

if __package__:
    from .mnist_model import main
else:
    from mnist_model import main


if __name__ == "__main__":
    main()

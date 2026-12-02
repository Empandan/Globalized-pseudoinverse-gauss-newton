from gauss_newton import *


def main():
    t, y, phi, jacobian = get_model("phi1", "data1")

    gauss_newton(
        phi, t, y, (1, 1),
        jacobian=jacobian,  # optional!
        printout=True
    )


if __name__ == "__main__":
    main()

const express = require("express");
const router = express.Router();
const User = require("../models/User");
const Otp = require("../models/Otp");
const { body, validationResult } = require("express-validator");
const bcrypt = require("bcryptjs");
var jwt = require("jsonwebtoken");
var fetchuser = require("../middleware/fetchuser");
const { sendOTP, verifyOTP } = require("../utils/otpHelper");

const JWT_SECRET = process.env.JWT_SECRET;

// ROUTE 1 : authentication for create user : /api/auth/createuser
router.post(
  "/createuser",
  [
    // enter a user's name
    body("name", "Enter a valid name").isLength({ min: 5 }),

    // enter a valid and non registered mail
    body("email")
      .isEmail()
      .withMessage("Enter a valid email")
      .custom(async (value) => {
        // check email is already registered or not
        const existingUser = await User.findOne({ email: value });
        if (existingUser) {
          throw new Error("User already exists");
        }
      }),

    // set password
    body("password", "Password must be atleast 8 characters").isLength({
      min: 8,
    }),
  ],

  // if there are error then return bad request and error
  async (req, res) => {
    let success = false;
    const errors = validationResult(req);

    if (!errors.isEmpty()) {
      return res.status(400).json({ errors: errors.array() });
    }

    try {
      // convert passwords into hashing
      const salt = bcrypt.genSaltSync(10);
      const secPass = bcrypt.hashSync(req.body.password, salt);

      // store details of user in db
      const user = await User.create({
        name: req.body.name,
        email: req.body.email,
        password: secPass,
      });

      const data = {
        user: {
          id: user.id,
        },
      };

      if (!JWT_SECRET) {
        throw new Error("JWT_SECRET is missing");
      }
      // generates authentication tokens
      const authToken = jwt.sign(data, JWT_SECRET);

      // send token to server
      let success = true;
      res.json({ success: true, authToken });
    } catch (error) {
      // return error if it occured
      console.error(error);
      res.status(500).send("Internal Server Error");
    }
  },
);
// ROUTE 2 : Login : /api/auth/login
router.post("/login", async (req, res) => {
  try {
    const { email, password } = req.body;

    const user = await User.findOne({ email });
    if (!user) return res.status(400).json({ error: "Invalid credentials" });

    const isMatch = await bcrypt.compare(password, user.password);
    if (!isMatch) return res.status(400).json({ error: "Invalid credentials" });

    const data = { user: { id: user.id } };
    const authToken = jwt.sign(data, JWT_SECRET);

    res.json({ success: true, authToken });
  } catch (error) {
    console.error(error);
    res.status(500).send("Internal Server Error");
  }
});

// ROUTE 3 : Get user : /api/auth/getuser
router.post("/getuser", fetchuser, async (req, res) => {
  try {
    const user = await User.findById(req.user.id).select("-password");
    res.json(user);
  } catch (error) {
    console.error(error);
    res.status(500).send("Internal Server Error");
  }
});

// ─────────────────────────────────────────────
// ROUTE 4 : Send OTP : /api/auth/send-otp
// ─────────────────────────────────────────────
router.post("/send-otp", async (req, res) => {
  try {
    const { name, email, password, type } = req.body;

    if (!email || !type) {
      return res.status(400).json({
        success: false,
        message: "Email and type are required",
      });
    }

    // ===== Signup =====
    if (type === "signup") {
      if (!name || !password) {
        return res.status(400).json({
          success: false,
          message: "Name and password are required",
        });
      }

      const existingUser = await User.findOne({ email });
      if (existingUser) {
        return res.status(409).json({
          success: false,
          message: "User already exists",
        });
      }

      await sendOTP(email, type, { name, password });

      return res.status(200).json({
        success: true,
        message: "OTP sent successfully",
      });
    }

    // ===== Reset Password =====
    if (type === "reset-password") {
      const existingUser = await User.findOne({ email });
      if (!existingUser) {
        return res.status(404).json({
          success: false,
          message: "No account found with this email",
        });
      }

      await sendOTP(email, type, {});

      return res.status(200).json({
        success: true,
        message: "OTP sent successfully",
      });
    }

    return res.status(400).json({
      success: false,
      message: "Invalid type",
    });
  } catch (error) {
    console.error("send-otp error:", error);
    return res.status(500).json({
      success: false,
      message: "Internal Server Error",
      error: error.message,
    });
  }
});

// ─────────────────────────────────────────────
// ROUTE 5 : Verify OTP : /api/auth/verify-otp
// ─────────────────────────────────────────────

router.post("/verify-otp", async (req, res) => {
  try {
    const { email, otp, type } = req.body;

    console.log("verify-otp body:", req.body);

    if (!email || !otp || !type) {
      return res.status(400).json({
        success: false,
        message: "Email, OTP and type are required",
      });
    }

    const result = await verifyOTP(email, otp, type);

    if (!result.success) {
      return res.status(400).json(result);
    }

    let user = null;

    if (type === "signup") {
      const existingUser = await User.findOne({ email });

      if (existingUser) {
        user = existingUser;
      } else {
        const tempUser = result.record?.tempUser;

        if (!tempUser || !tempUser.name || !tempUser.password) {
          return res.status(400).json({
            success: false,
            message: "Temporary signup data missing",
          });
        }

        const salt = await bcrypt.genSalt(10);
        const secPass = await bcrypt.hash(tempUser.password, salt);

        user = await User.create({
          name: tempUser.name,
          email,
          password: secPass,
          isVerified: true,
        });
      }
    }

    // ✅ Handle reset-password type
    if (type === "reset-password") {
      user = await User.findOne({ email });

      if (!user) {
        return res.status(404).json({
          success: false,
          message: "No account found with this email",
        });
      }

      // OTP verified — delete it and return success (no authToken needed)
      await Otp.deleteMany({ email, type });

      return res.status(200).json({
        success: true,
        message: "OTP verified successfully",
      });
    }

    if (!user) {
      return res.status(500).json({
        success: false,
        message: "User creation failed",
      });
    }

    const payload = {
      user: {
        id: user.id,
      },
    };

    const authToken = jwt.sign(
      payload,
      process.env.JWT_SECRET,
      { expiresIn: "7d" }
    );

    await Otp.deleteMany({ email, type });

    return res.status(200).json({
      success: true,
      message: "OTP verified successfully",
      authToken,
    });

  } catch (error) {
    console.error("verify-otp error:", error);
    return res.status(500).json({
      success: false,
      message: "Internal Server Error",
      error: error.message,
    });
  }
});

// ─────────────────────────────────────────────
// ROUTE 6 : Reset password : /api/auth/reset-password
// ─────────────────────────────────────────────
router.post(
  "/reset-password",
  [
    body("email").isEmail().withMessage("Enter a valid email"),
    body("newPassword", "Password must be atleast 8 characters").isLength({
      min: 8,
    }),
  ],

  async (req, res) => {
    console.log("reset-password body:", req.body);
    const errors = validationResult(req);
    if (!errors.isEmpty())
      return res.status(400).json({ success: false, errors: errors.array() });

    try {
      const { email, newPassword } = req.body;

      const user = await User.findOne({ email });
      if (!user) {
        return res.status(404).json({
          success: false,
          message: "No account found with this email",
        });
      }

      const salt = bcrypt.genSaltSync(10);
      const secPass = bcrypt.hashSync(newPassword, salt);

      await User.findOneAndUpdate({ email }, { password: secPass });

      res.json({ success: true, message: "Password updated successfully" });

    } catch (error) {
      console.error(error);
      res.status(500).json({
        success: false,
        message: "Internal Server Error",
        error: error.message,
      });
    }
  }
);

module.exports = router;

const express = require("express");
const router = express.Router();
const User = require("../models/User");
const { body, validationResult } = require("express-validator");
const bcrypt = require("bcryptjs");
var jwt = require("jsonwebtoken");
var fetchuser = require("../middleware/fetchuser");

const JWT_SECRET = "viveksharma";

// ROUTE 1 : authentication for create user : /api/auth/createuser
router.post("/createuser",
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
    let success= false;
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

      // generates authentication tokens
      const authToken = jwt.sign(data, JWT_SECRET);
      
      // send token to server
      let success= true;
      res.json({ success: true, authToken });
    } 
    
    // return error if it occured
    catch (error) {
      console.error(error);
      res.status(500).send("Internal Server Error");
    }
  },
);

// ROUTE 2 :authentication for create user : /api/auth/login
router.post("/login", async (req, res) => {
  try {

    // get email and password from body
    const { email, password } = req.body;

    // check if user exists
    const user = await User.findOne({ email });

    if (!user) {
      return res.status(400).json({ error: "Invalid credentials" });
    }

    // compare password
    const isMatch = await bcrypt.compare(password, user.password);

    if (!isMatch) {
      return res.status(400).json({ error: "Invalid credentials" });
    }

    // create token data
    const data = {
      user: {
        id: user.id
      }
    };

    // generate JWT token
    const authToken = jwt.sign(data, JWT_SECRET);

    // send token from server
    res.json({
      success: true,
      authToken
    });

  } 
  
  // return error if it occured
  catch (error) {
    console.error(error);
    res.status(500).send("Internal Server Error");
  }
});

// ROUTE 3 :authentication for create user : /api/auth/getuser
router.post("/getuser", fetchuser, async (req, res) => {
  try {
    userID = req.user.id;
    const user = await User.findById(userID).select('-password');

    // send user data
    res.json(user); 
  } catch (error) {
    console.error(error);
    res.status(500).send("Internal Server Error");
  }
})
module.exports = router;

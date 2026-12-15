// Copyright 2019-2020 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

///
/// \file   CcdbApi.h
/// \author Barthelemy von Haller, Sandro Wenzel
///

#ifndef PROJECT_CCDBAPI_H
#define PROJECT_CCDBAPI_H

#include <string>
#include <string_view>
#include <memory>
#include <map>
#include <TObject.h>
#include <TMessage.h>
#include "CCDB/CcdbObjectInfo.h"
#include <CommonUtils/ConfigurableParam.h>
#include <type_traits>
#include <vector>

#if !defined(__CINT__) && !defined(__MAKECINT__) && !defined(__ROOTCLING__) && !defined(__CLING__)
#include "MemoryResources/MemoryResources.h"
#include <boost/interprocess/sync/named_semaphore.hpp>
#include <TJAlienCredentials.h>
#else
class TJAlienCredentials;
#endif

// libcurl and the downloader are implementation details of CcdbApi.cxx;
// only opaque handles appear below, so neither header is needed here.
struct curl_slist;

class TFile;
#include <TGrid.h>

namespace o2
{
namespace ccdb
{

class CCDBQuery;
class CCDBDownloader;

/**
 * Interface to the CCDB.
 * It uses Curl to talk to the REST api.
 *
 * @todo use smart pointers ?
 * @todo handle errors and exceptions
 * @todo extend code coverage
 */
/// stands in for libcurl's `typedef void CURL` without including <curl/curl.h>
using CurlHandle = void;

class CcdbApi //: public DatabaseInterface
{
 public:
  /// \brief Default constructor
  CcdbApi();
  /// \brief Default destructor
  virtual ~CcdbApi();

  // Delete copy and copy assignment constructor
  CcdbApi(const CcdbApi&) = delete;
  void operator=(const CcdbApi&) = delete;

  const std::string getUniqueAgentID() const { return mUniqueAgentID; }

  static bool checkAlienToken();

  /**
   * Initialize connection to CCDB
   *
   * @param hosts The URLs to the CCDB (e.g. "ccdb-test.cern.ch:8080" or to a local snapshot "file:///tmp/CCDBSnapshot"),
   * separated with "," or ";" ("https://localhost:8080,https://ccdb-test.cern.ch:8080")
   */
  void init(std::string const& hosts);

  /**
   * Query current URL
   *
   */
  std::string const& getURL() const { return mUrl; }

  /**
   * Check if we are in a snapshot mode
   *
   */
  bool isSnapshotMode() const { return mInSnapshotMode; }

  /**
   * Create a binary image of the arbitrary type object, if CcdbObjectInfo pointer is provided, register there
   *
   * the assigned object class name and the filename
   * @param obj: Raw pointer to the object to store.
   * @param info: optinal info where assigned object name and filename will be filled
   */
  template <typename T>
  inline static std::unique_ptr<std::vector<char>> createObjectImage(const T* obj, CcdbObjectInfo* info = nullptr)
  {
    return createObjectImage(reinterpret_cast<const void*>(obj), typeid(T), info);
  }

  /**
   * Create a binary image of the TObject, if CcdbObjectInfo pointer is provided, register there
   *
   * the assigned object class name and the filename
   * @param obj: Raw pointer to the object to store.
   * @param info: optinal info where assigned object name and filename will be filled
   */
  static std::unique_ptr<std::vector<char>> createObjectImage(const TObject* obj, CcdbObjectInfo* info = nullptr);

  /**
   * Create a binary image of the object, if CcdbObjectInfo pointer is provided, register there
   *
   * the assigned object class name and the filename
   * @param obj: Raw pointer to the object to store.
   * @param tinfo: object type info
   * @param info: optinal info where assigned object name and filename will be filled
   */
  static std::unique_ptr<std::vector<char>> createObjectImage(const void* obj, std::type_info const& tinfo, CcdbObjectInfo* info = nullptr);

  /**
   * Store into the CCDB a TFile containing the ROOT object.
   *
   * @param rootObject Raw pointer to the object to store.
   * @param path The path where the object is going to be stored.
   * @param metadata Key-values representing the metadata for this object.
   * @param startValidityTimestamp Start of validity. If omitted, current timestamp is used.
   * @param endValidityTimestamp End of validity. If omitted, current timestamp + 1 day is used.
   * @return 0 -> ok,
   *         positive number -> curl error (https://curl.se/libcurl/c/libcurl-errors.html),
   *         -1 : object bigger than maxSize,
   *         -2 : curl initialization error
   */
  int storeAsTFile(const TObject* rootObject, std::string const& path, std::map<std::string, std::string> const& metadata,
                   long startValidityTimestamp = -1, long endValidityTimestamp = -1, std::vector<char>::size_type maxSize = 0 /*bytes*/) const;

  /**
   * Store into the CCDB a TFile containing an object of type T (which needs to have a ROOT dictionary)
   *
   * @param obj Raw pointer to the object to store.
   * @param path The path where the object is going to be stored.
   * @param metadata Key-values representing the metadata for this object.
   * @param startValidityTimestamp Start of validity. If omitted, current timestamp is used.
   * @param endValidityTimestamp End of validity. If omitted, current timestamp + 1 day is used.
   * @return 0 -> ok,
   *         positive number -> curl error (https://curl.se/libcurl/c/libcurl-errors.html),
   *         -1 : object bigger than maxSize,
   *         -2 : curl initialization error
   */
  template <typename T>
  int storeAsTFileAny(const T* obj, std::string const& path, std::map<std::string, std::string> const& metadata,
                      long startValidityTimestamp = -1, long endValidityTimestamp = -1, std::vector<char>::size_type maxSize = 0 /*bytes*/) const
  {
    return storeAsTFile_impl(reinterpret_cast<const void*>(obj), typeid(T), path, metadata, startValidityTimestamp, endValidityTimestamp, maxSize);
  }

  // interface for storing TObject via storeAsTFileAny
  int storeAsTFileAny(const TObject* rootobj, std::string const& path, std::map<std::string, std::string> const& metadata,
                      long startValidityTimestamp = -1, long endValidityTimestamp = -1, std::vector<char>::size_type maxSize = 0 /*bytes*/) const
  {
    return storeAsTFile(rootobj, path, metadata, startValidityTimestamp, endValidityTimestamp, maxSize);
  }

  /**
   * Retrieve object at the given path for the given timestamp.
   *
   * @param path The path where the object is to be found.
   * @param metadata Key-values representing the metadata to filter out objects.
   * @param timestamp Timestamp of the object to retrieve. If omitted, current timestamp is used.
   * @param headers Map to be populated with the headers we received, if it is not null.
   * @param optional etag from previous call
   * @param optional createdNotAfter upper time limit for the object creation timestamp (TimeMachine mode)
   * @param optional createdNotBefore lower time limit for the object creation timestamp (TimeMachine mode)
   * @return the object, or nullptr if none were found or type does not match serialized type.
   */
  template <typename T>
  typename std::enable_if<!std::is_base_of<o2::conf::ConfigurableParam, T>::value, T*>::type
    retrieveFromTFileAny(std::string const& path, std::map<std::string, std::string> const& metadata,
                         long timestamp = -1, std::map<std::string, std::string>* headers = nullptr, std::string const& etag = "",
                         const std::string& createdNotAfter = "", const std::string& createdNotBefore = "") const;

  template <typename T>
  typename std::enable_if<std::is_base_of<o2::conf::ConfigurableParam, T>::value, T*>::type
    retrieveFromTFileAny(std::string const& path, std::map<std::string, std::string> const& metadata,
                         long timestamp = -1, std::map<std::string, std::string>* headers = nullptr, std::string const& etag = "",
                         const std::string& createdNotAfter = "", const std::string& createdNotBefore = "") const;

  /**
   * Delete all versions of the object at this path.
   *
   * @todo Raise an exception if no such object exist.
   * @param path
   */
  void truncate(std::string const& path) const;

  /**
   * Delete the matching version of this object.
   *
   * @todo Raise an exception if no such object exist.
   * @param path Path to the object to delete
   * @param timestamp Timestamp of the object to delete.
   */
  void deleteObject(std::string const& path, long timestamp = -1) const;

  /**
   * Update the metadata of the object defined by the provided timestamp, and id if provided.
   * @param path Path to the object to update
   * @param metadata The metadata to update
   * @param timestamp The timestamp to select the object
   * @param id The id, if any, to select the object
   * @return anithing non-0 is CURL error code or -1
   */
  int updateMetadata(std::string const& path, std::map<std::string, std::string> const& metadata, long timestamp, std::string const& id = "", long newEOV = 0);

  /**
   * Return the listing of objects, and in some cases subfolders, matching this path.
   * The path can contain sql patterns (correctly encoded) or regexps.
   *
   * In the case where there is no pattern, the list of subfolders is returned along with all the objects at
   * this path. It does not work recursively and objects from the subfolders are not returned.
   *
   * In the case where there is a pattern, subfolders are not returned and any object matching the pattern will
   * be returned, including those in subfolders if they match.
   *
   * Example : Task/Detector will return objects and subfolders in /Task/Detector but not the object(s) in
   * /Task/Detector/Sub.
   * Example : Task/Detector/.* will return any object below Detector recursively.
   * Example : Te*e* will return any object matching this pattern, including Test/detector and TestSecond/A/B.
   *
   * @todo accept should use an enum class.
   * @param path The path to the folder we want to list the children of (default : top dir).
   * @param latestOnly In case there are several versions of the same object, list only the latest one.
   * @param returnFormat The format of the returned string -> one of "text/plain (default)", "application/json", "text/xml"
   * @return The listing of folder and/or objects in the format requested
   */
  std::string list(std::string const& path = "", bool latestOnly = false, std::string const& returnFormat = "text/plain", long createdNotAfter = -1, long createdNotBefore = -1) const;

  /**
   * Make a local snapshot of all valid objects, given a timestamp, of the CCDB under a given local path.
   * This is doing a recursive list and fetching the files locally.
   */
  void snapshot(std::string const& ccdbrootpath, std::string const& localDir, long timestamp) const;

  /**
   * Check whether the url is reachable.
   * @param url The url to test.
   * @return a bool indicating whether the url is reachable or not.
   */
  bool isHostReachable() const;

  /**
   * Helper function to extract the list of sub-folders from a list reply into a vector container.
   * Can be used to achieve full recursive traversal/listing of the CCDB.
   *
   * @param reply The reply that we got from a GET/browse sort of request.
   * @return The vector of sub-folders.
   */
  std::vector<std::string> parseSubFolders(std::string const& reply) const;

  /**
   * Function returning the complete list of (recursive) paths below a given top path
   *
   * @param top The top folder from which to search
   * @return The vector of all possible CCDB folders
   */
  std::vector<std::string> getAllFolders(std::string const& top) const;

  /**
   *  Simple function to retrieve the blob corresponding to some path and timestamp.
   *  Saves the blob locally to a binary file with the following properties:
   *  a) The base destination directory is given by "targetdir" (will be created if not present)
   *  b) If preservePathStructure == true; Additional sub-folders corresponding to "path" will be created inside "targetdir".
   *  c) The filename on disc will be determined by localFileName, or in case localFilename="" from the filename returned by CCDB meta data.
   *
   *  @return: True in case operation successful or false if there was a failure/problem.
   */
  bool retrieveBlob(std::string const& path, std::string const& targetdir, std::map<std::string, std::string> const& metadata, long timestamp,
                    bool preservePathStructure = true, std::string const& localFileName = "snapshot.root", std::string const& createdNotAfter = "", std::string const& createdNotBefore = "", std::map<std::string, std::string>* headers = nullptr) const;

  /**
   * Retrieve the headers of a CCDB entry, if it exists.
   * @param path The path where the object is to be found.
   * @param metadata Key-values representing the metadata to filter out objects.
   * @param timestamp Timestamp of the object to retrieve. If omitted, current timestamp is used.
   * @return A map containing the headers. The map is empty if no CCDB entry can be found.
   * If a snapshot of the path is used for its object and its stored validity covers the timestamp, its stored headers
   * are returned without asking the server.
   */
  std::map<std::string, std::string> retrieveHeaders(std::string const& path, std::map<std::string, std::string> const& metadata, long timestamp = -1) const;

  /**
   * A helper function to extract an object from an existing in-memory TFile
   * @param file a TFile instance
   * @param cl The TClass object describing the serialized type
   * @return raw pointer to created object
   */
  static void* extractFromTFile(TFile& file, TClass const* cl, const char* what = CCDBOBJECT_ENTRY);

  /** Get headers associated to a given CCDBEntry on the server.
   * @param url the url which refers to the objects
   * @param etag of the previous reply
   * @param headers the headers found in the request. Will be emptied when we return false.
   * @return true if the headers where updated WRT last time, false if the previous results can still be used.
   */
  static bool getCCDBEntryHeaders(std::string const& url, std::string const& etag, std::vector<std::string>& headers, const std::string& agentID = "");

  /**
   * Extract the possible locations for a file and check whether or not
   * the current cached object is still valid.
   * @param headers the headers to be parsed
   * @param pfns the vector of pfns to be filled.
   * @param etag the etag to be updated with the new value
   */
  static void parseCCDBHeaders(std::vector<std::string> const& headers, std::vector<std::string>& pfns, std::string& etag);

  /**
   * Extracts meta-information of the query from a TFile containing the CCDB blob.
   */
  static CCDBQuery* retrieveQueryInfo(TFile&);

  /**
   * Extracts meta-information associated to the CCDB blob sitting in given TFile.
   */
  static std::map<std::string, std::string>* retrieveMetaInfo(TFile&);

  /**
   * Generates a file-name where the object will be stored (usually, from the provided class name)
   */
  static std::string generateFileName(const std::string& inp);

  constexpr static const char* CCDBQUERY_ENTRY = "ccdb_query";
  constexpr static const char* CCDBMETA_ENTRY = "ccdb_meta";
  constexpr static const char* CCDBOBJECT_ENTRY = "ccdb_object";

  /**
   * Set curl SSL options. The client still will be able to connect to non-ssl endpoints
   * @param curl curl handler
   * @return
   */
  static void curlSetSSLOptions(CurlHandle* curl);

  TObject* retrieve(std::string const& path, std::map<std::string, std::string> const& metadata, long timestamp) const;

  TObject* retrieveFromTFile(std::string const& path, std::map<std::string, std::string> const& metadata, long timestamp,
                             std::map<std::string, std::string>* headers, std::string const& etag,
                             const std::string& createdNotAfter, const std::string& createdNotBefore) const;
  void loadFileToMemory(std::vector<char>& dest, std::string const& path,
                        std::map<std::string, std::string> const& metadata, long timestamp,
                        std::map<std::string, std::string>* headers, std::string const& etag,
                        const std::string& createdNotAfter, const std::string& createdNotBefore, bool considerSnapshot = true) const;

#if !defined(__CINT__) && !defined(__MAKECINT__) && !defined(__ROOTCLING__) && !defined(__CLING__)
  typedef struct RequestContext {
    o2::pmr::vector<char>& dest;
    std::string path;
    std::map<std::string, std::string> const& metadata;
    long timestamp;
    std::map<std::string, std::string>& headers;
    std::string etag;
    std::string createdNotAfter;
    std::string createdNotBefore;
    bool considerSnapshot;

    RequestContext(o2::pmr::vector<char>& d,
                   std::map<std::string, std::string> const& m,
                   std::map<std::string, std::string>& h)
      : dest(d), metadata(m), headers(h) {}
  } RequestContext;

  // Stores file associated with requestContext as a snapshot.
  void saveSnapshot(RequestContext& requestContext) const;

  // Schedules download via CCDBDownloader, but doesn't perform it until mUVLoop is ran.
  void scheduleDownload(RequestContext& requestContext, size_t* requestCounter) const;

  void getFromSnapshot(bool createSnapshot, std::string const& path,
                       long timestamp, std::map<std::string, std::string>& headers,
                       std::string& snapshotpath, o2::pmr::vector<char>& dest, int& fromSnapshot, std::string const& etag) const;
  void releaseNamedSemaphore(boost::interprocess::named_semaphore* sem, std::string const& path) const;
  boost::interprocess::named_semaphore* createNamedSemaphore(std::string const& path) const;
  static std::string determineSemaphoreName(std::string const& basedir, std::string const& objectpath);
  // queries and optionally removes a named semaphore from the system
  // returns true when successful (either found or found + removed)
  static bool removeSemaphore(std::string const& name, bool remove = false);
  static void removeLeakingSemaphores(std::string const& basedir, bool remove = false);

  void loadFileToMemory(o2::pmr::vector<char>& dest, const std::string& path, std::map<std::string, std::string>* localHeaders = nullptr, bool fetchLocalMetaData = true) const;
  void loadFileToMemory(o2::pmr::vector<char>& dest, std::string const& path,
                        std::map<std::string, std::string> const& metadata, long timestamp,
                        std::map<std::string, std::string>* headers, std::string const& etag,
                        const std::string& createdNotAfter, const std::string& createdNotBefore, bool considerSnapshot = true) const;

  // Loads files from alien and cvmfs into given destination.
  bool loadLocalContentToMemory(o2::pmr::vector<char>& dest, std::string& url) const;

  // add annotated flattened headers in the end of the blob
  static void appendFlatHeader(o2::pmr::vector<char>& dest, const std::map<std::string, std::string>& headers);

  // the failure to load the file to memory is signaled by 0 size and non-0 capacity
  static bool isMemoryFileInvalid(const o2::pmr::vector<char>& v) { return v.size() == 0 && v.capacity() > 0; }
  template <typename T>
  static T* extractFromMemoryBlob(o2::pmr::vector<char>& blob)
  {
    auto obj = static_cast<T*>(interpretAsTMemFileAndExtract(blob.data(), blob.size(), typeid(T)));
    if constexpr (std::is_base_of<o2::conf::ConfigurableParam, T>::value) {
      auto& param = const_cast<typename std::remove_const<T&>::type>(T::Instance());
      param.syncCCDBandRegistry(obj);
      obj = &param;
    }
    return obj;
  }

  /**
   * Retrieves files either as snapshot or schedules them to be downloaded via CCDBDownloader.
   *
   * @param requestContext Structure giving details about the transfer.
   * @param fromSnapshot After navigateSourcesAndLoadFile returns signals whether file was retrieved from snapshot.
   * @param requestCounter Pointer to the variable storing the number of requests to be done.
   */
  void navigateSourcesAndLoadFile(RequestContext& requestContext, int& fromSnapshot, size_t* requestCounter) const;

  /**
   * Retrieves files described via RequestContexts into memory. Downloads are performed in parallel via CCDBDownloader.
   *
   * @param requestContext Structure giving details about the transfer.
   */
  void vectoredLoadFileToMemory(std::vector<RequestContext>& requestContext) const;
#endif

 private:
  // Sets the unique agent ID
  void setUniqueAgentID();

  /**
   * Schedules download of data associated with the curl_handle. Doing that increments the requestCounter by 1. Requests are performed by running the mUVLoop
   *
   * @param handle CURL handle associated with the request.
   * @param requestCounter Pointer to the variable storing the number of requests to be done.
   */
  void asynchPerform(CurlHandle* handle, size_t* requestCounter) const;

  // internal helper function to update a CCDB file with meta information
  static void updateMetaInformationInLocalFile(std::string const& filename, std::map<std::string, std::string> const* headers, CCDBQuery const* querysummary = nullptr);

  // report what file is read and for which purpose
  void logReading(const std::string& path, long ts, const std::map<std::string, std::string>* headers, const std::string& comment) const;

  /**
   * Initialize in local mode; Objects will be retrieved from snapshot
   *
   * @param snapshotpath (e.g. "/path/CCDBSnapshot/")
   */
  void initInSnapshotMode(std::string const& snapshotpath)
  {
    mSnapshotTopPath = snapshotpath.empty() ? "." : snapshotpath;
    mInSnapshotMode = true;
  }

  /**
   * Transform and return a string representation of the given timestamp.
   *
   * @param timestamp
   * @return a string representation of the given timestamp.
   */
  std::string getTimestampString(long timestamp) const;

  /**
   * Build the full url to store an object.
   *
   * @param path The path where the object is going to be stored.
   * @param metadata Key-values representing the metadata for this object.
   * @param startValidityTimestamp Start of validity. If omitted or negative, the current timestamp is used.
   * @param endValidityTimestamp End of validity. If omitted or negative, current timestamp + 1 day is used.
   * @return The full url to store an object (url / startValidity / endValidity / [metadata &]* )
   */
  std::string getFullUrlForStorage(CurlHandle* curl, const std::string& path, const std::string& objtype,
                                   const std::map<std::string, std::string>& metadata,
                                   long startValidityTimestamp = -1, long endValidityTimestamp = -1, int hostIndex = 0) const;

  /**
   * Build the full url to store an object.
   * @param path The path where the object is going to be found.
   * @param metadata Key-values representing the metadata for this object.
   * @param timestamp When the object we retrieve must be valid. If omitted or negative, the current timestamp is used.
   * @return The full url to store an object (url / startValidity / endValidity / [metadata &]* )
   */
  std::string getFullUrlForRetrieval(CurlHandle* curl, const std::string& path, const std::map<std::string, std::string>& metadata,
                                     long timestamp = -1, int hostIndex = 0) const;

 public:
  /**
   * A generic method to store a binary buffer (e.g. an image of the TMemFile)
   * @return 0 -> ok,
   *         positive number -> curl error (https://curl.se/libcurl/c/libcurl-errors.html),
   *         -1 : object bigger than maxSize,
   *         -2 : curl initialization error
   */
  int storeAsBinaryFile(const char* buffer, size_t size, const std::string& fileName, const std::string& objectType,
                        const std::string& path, const std::map<std::string, std::string>& metadata,
                        long startValidityTimestamp, long endValidityTimestamp, std::vector<char>::size_type maxSize = 0 /*in bytes*/) const;

  /**
   * A generic helper implementation to store an obj whose type is given by a std::type_info
   * @return 0 -> ok,
   *         positive number -> curl error (https://curl.se/libcurl/c/libcurl-errors.html),
   *         -1 : object bigger than maxSize,
   *         -2 : curl initialization error
   */
  int storeAsTFile_impl(const void* obj1, std::type_info const& info, std::string const& path, std::map<std::string, std::string> const& metadata,
                        long startValidityTimestamp = -1, long endValidityTimestamp = -1, std::vector<char>::size_type maxSize = 0 /*in bytes*/) const;

  /**
   * A generic helper implementation to query obj whose type is given by a std::type_info
   * @return 0 -> ok,
   *         positive number -> curl error (https://curl.se/libcurl/c/libcurl-errors.html),
   *         -1 : object bigger than maxSize,
   *         -2 : curl initialization error
   */
  void* retrieveFromTFile(std::type_info const&, std::string const& path, std::map<std::string, std::string> const& metadata,
                          long timestamp = -1, std::map<std::string, std::string>* headers = nullptr, std::string const& etag = "",
                          const std::string& createdNotAfter = "", const std::string& createdNotBefore = "") const;

  /**
   * Run the uvLoop belonging to mDownloader once.
   *
   * @param noWait Using this flag will cause the loop to run only if sockets have pendind data.
   */
  void runDownloaderLoop(bool noWait);
  /**
   * Set the number of times curl should retry in case of failure and the delay between thte attempts.
   * @param numberRetries
   * @param delay
   */
  void setCurlRetriesParameters(int numberRetries, int delay = 100000 /* microseconds */)
  {
    mCurlRetries = numberRetries;
    mCurlDelayRetries = delay;
  }

 private:
  /**
   * A helper function to extract object from a local ROOT file
   * @param filename name of ROOT file
   * @param cl The TClass object describing the serialized type
   * @return raw pointer to created object (and headers of answer)
   */
  void* extractFromLocalFile(std::string const& filename, std::type_info const& tinfo, std::map<std::string, std::string>* headers) const;

  /**
   * Helper function to download binary content from alien://, cvmfs or local storage
   * @param fullUrl The alien URL
   * @param tcl The TClass object describing the serialized type
   * @return raw pointer to created object
   */
  void* downloadFilesystemContent(std::string const& fullUrl, std::type_info const& tinfo, std::map<std::string, std::string>* headers) const;

  // initialize the TGrid (Alien connection)
  bool initTGrid() const;

  /// Queries the CCDB server and navigates through possible redirects until binary content is found; Retrieves content as instance
  /// given by tinfo if that is possible. Returns nullptr if something fails...
  void* navigateURLsAndRetrieveContent(CurlHandle*, std::string const& url, std::type_info const& tinfo, std::map<std::string, std::string>* headers) const;

  // helper that interprets a content chunk as TMemFile and extracts the object therefrom
  static void* interpretAsTMemFileAndExtract(char* contentptr, size_t contentsize, std::type_info const& tinfo);

  /**
   * Initialization of CurlHandle*/
  void curlInit();

  // convert type_info to TClass, throw on failure
  static TClass* tinfo2TClass(std::type_info const& tinfo);

  typedef size_t (*CurlWriteCallback)(void*, size_t, size_t, void*);

  void initCurlOptionsForRetrieve(CurlHandle* curlHandle, void* pointer, CurlWriteCallback writeCallback, bool followRedirect = true) const;

  /// initialize HTTPS header information for the CURL handle. Needs to be given an existing curl_slist* pointer to work with (may be nullptr), which needs to be free by the caller.
  void initCurlHTTPHeaderOptionsForRetrieve(CurlHandle* curlHandle, curl_slist*& option_list, long timestamp, std::map<std::string, std::string>* headers, std::string const& etag, const std::string& createdNotAfter, const std::string& createdNotBefore, std::string_view url) const;

  bool receiveToFile(FILE* fileHandle, std::string const& path, std::map<std::string, std::string> const& metadata,
                     long timestamp, std::map<std::string, std::string>* headers = nullptr, std::string const& etag = "",
                     const std::string& createdNotAfter = "", const std::string& createdNotBefore = "", bool followRedirect = true) const;

  bool receiveToMemory(void* chunk, std::string const& path, std::map<std::string, std::string> const& metadata,
                       long timestamp, std::map<std::string, std::string>* headers = nullptr, std::string const& etag = "",
                       const std::string& createdNotAfter = "", const std::string& createdNotBefore = "", bool followRedirect = true) const;

  bool receiveObject(void* dataHolder, std::string const& path, std::map<std::string, std::string> const& metadata,
                     long timestamp, std::map<std::string, std::string>* headers, std::string const& etag,
                     const std::string& createdNotAfter, const std::string& createdNotBefore, bool followRedirect, CurlWriteCallback writeCallback) const;

  /**
   * Initialize hostsPool
   * @param hosts string with hosts separated by "," or ";"
   */
  void initHostsPool(std::string hosts);

  std::string getHostUrl(int hostIndex) const;

  /**
   * Function to check the keys for metadata
   * see https://developers.cloudflare.com/rules/transform/request-header-modification/reference/header-format/
   */
  void checkMetadataKeys(std::map<std::string, std::string> const& metadata) const;

  std::string getSnapshotDir(const std::string& topdir, const std::string& path) const { return topdir + "/" + path; }
  std::string getSnapshotFile(const std::string& topdir, const std::string& path, const std::string& sfile = "snapshot.root") const
  {
    return getSnapshotDir(topdir, path) + '/' + sfile;
  }

  template <typename MAP> // can be either std::map or std::multimap
  static size_t getFlatHeaderSize(const MAP& Headers)
  {
    size_t hsize = sizeof(int) + sizeof(FlatHeaderAnnot); // annotation size
    for (auto& h : Headers) {
      hsize += h.first.length() + h.second.length() + 2; // 2*(string_buffer + terminating null character)
    }
    return hsize;
  }

  // tmp helper and single point of entry for a CURL perform call
  // helps to switch between easy handle perform and multi handles in a single place
  int CURL_perform(CurlHandle* handle) const; // returns a CURLcode

  mutable CCDBDownloader* mDownloader = nullptr; //! the multi-handle (async) CURL downloader
  bool mIsCCDBDownloaderPreferred = false;
  /// Base URL of the CCDB (with port)
  std::string mUniqueAgentID{}; // Unique User-Agent ID communicated to server for logging
  std::string mUrl{};
  std::vector<std::string> hostsPool{};
  std::string mSnapshotTopPath{};    // root of the snaphot in the snapshot backend mode, i.e. with init("file://<dir>) call
  std::string mSnapshotCachePath{};  // root of the local snapshot (to fill or impose, even if not in the snapshot backend mode)
  bool mPreferSnapshotCache = false; // if snapshot is available, don't try to query its validity even in non-snapshot backend mode
  bool mInSnapshotMode = false;
  mutable TGrid* mAlienInstance = nullptr;                       // a cached connection to TGrid (needed for Alien locations)
  bool mNeedAlienToken = true;                                   // On EPN and FLP we use a local cache and don't need the alien token
  static std::unique_ptr<TJAlienCredentials> mJAlienCredentials; // access JAliEn credentials
  int mCurlRetries = 3;
  int mCurlDelayRetries = 100000; // in microseconds
  size_t mCurlTimeoutDownload = 15; // download timeout in seconds, can be configured via ALICEO2_CCDB_CURL_TIMEOUT_DOWNLOAD, updated according to the deployment mode
  size_t mCurlTimeoutUpload = 15;   // upload timeout in seconds, can be configured via ALICEO2_CCDB_CURL_TIMEOUT_UPLOAD, updated according to the deployment mode

  static constexpr char FlatHeaderAnnot[] = "$HEADER$"; // annotation for flat header

  ClassDefNV(CcdbApi, 1);
};

template <typename T>
typename std::enable_if<!std::is_base_of<o2::conf::ConfigurableParam, T>::value, T*>::type
  CcdbApi::retrieveFromTFileAny(std::string const& path, std::map<std::string, std::string> const& metadata,
                                long timestamp, std::map<std::string, std::string>* headers, std::string const& etag,
                                const std::string& createdNotAfter, const std::string& createdNotBefore) const
{
  return static_cast<T*>(retrieveFromTFile(typeid(T), path, metadata, timestamp, headers, etag, createdNotAfter, createdNotBefore));
}

template <typename T>
typename std::enable_if<std::is_base_of<o2::conf::ConfigurableParam, T>::value, T*>::type
  CcdbApi::retrieveFromTFileAny(std::string const& path, std::map<std::string, std::string> const& metadata,
                                long timestamp, std::map<std::string, std::string>* headers, std::string const& etag,
                                const std::string& createdNotAfter, const std::string& createdNotBefore) const
{
  auto obj = retrieveFromTFile(typeid(T), path, metadata, timestamp, headers, etag, createdNotAfter, createdNotBefore);
  if (obj) {
    auto& param = const_cast<typename std::remove_const<T&>::type>(T::Instance());
    param.syncCCDBandRegistry(obj);
    return &param;
  }
  return static_cast<T*>(obj);
}

} // namespace ccdb
} // namespace o2

#endif // PROJECT_CCDBAPI_H
